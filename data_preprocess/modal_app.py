"""
Run recipe quality filtering on Modal.com (cloud GPU + vLLM).

Setup:
  pip install -r requirements-modal.txt
  modal setup          # one-time auth
  modal secret create huggingface HF_TOKEN=<token>   # if model needs HF auth

Usage:
  modal run data_preprocess/modal_app.py --resume
  modal run data_preprocess/modal_app.py --limit 100
  modal run data_preprocess/modal_app.py --download-only

  # Or download directly via Modal Volume CLI:
  python -m modal volume get foodhub-preprocess-data checkpoints/filter_progress.jsonl data_preprocess/checkpoints/filter_progress.jsonl --force
  python -m modal volume get foodhub-preprocess-data output/recipes_for_review.csv data_preprocess/output/recipes_for_review.csv --force

Environment (optional):
  MODAL_MODEL_NAME=Qwen/Qwen3-4B-AWQ
  MODAL_GPU=B200
  MODAL_MAX_NUM_SEQS=128
  FILTER_IN_FLIGHT=128
  MODAL_CPU=8.0
  MODAL_MEMORY_MIB=32768
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "foodhub-recipe-filter"
MODEL_NAME = os.getenv("MODAL_MODEL_NAME", "Qwen/Qwen3-4B-AWQ")
MODAL_GPU = os.getenv("MODAL_GPU", "B200")
MODAL_CPU = float(os.getenv("MODAL_CPU", "8.0"))
MODAL_MEMORY_MIB = int(os.getenv("MODAL_MEMORY_MIB", "32768"))
MAX_MODEL_LEN = int(os.getenv("MODAL_MAX_MODEL_LEN", "4096"))
GPU_MEMORY_UTILIZATION = float(os.getenv("MODAL_GPU_MEMORY_UTILIZATION", "0.50"))
MAX_NUM_SEQS = int(os.getenv("MODAL_MAX_NUM_SEQS", "128"))
IN_FLIGHT = int(os.getenv("FILTER_IN_FLIGHT", str(MAX_NUM_SEQS)))
FIELD_TRUNCATE_CHARS = int(os.getenv("FILTER_FIELD_TRUNCATE_CHARS", "400"))
CHECKPOINT_COMMIT_EVERY = int(os.getenv("MODAL_CHECKPOINT_COMMIT_EVERY", "200"))
LLM_TEMPERATURE = float(os.getenv("FILTER_LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.getenv("FILTER_LLM_MAX_TOKENS", "256"))
VLLM_PORT = 8000
MINUTES = 60

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RECIPES = REPO_ROOT.parent / "recipe_data" / "recipes.csv"
LOCAL_CHECKPOINT = (
    REPO_ROOT / "data_preprocess" / "checkpoints" / "filter_progress.jsonl"
)
LOCAL_REVIEW = REPO_ROOT / "data_preprocess" / "output" / "recipes_for_review.csv"

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.11"
    )
    .entrypoint([])
    .uv_pip_install(
        "vllm==0.24.0",
        "pandas>=2.2.0",
        "tqdm>=4.66.0",
        "openai>=1.76.0",
        "httpx>=0.28.0",
        "pydantic>=2.12.0",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("data_preprocess")
)

hf_cache_vol = modal.Volume.from_name("foodhub-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("foodhub-vllm-cache", create_if_missing=True)
data_vol = modal.Volume.from_name("foodhub-preprocess-data", create_if_missing=True)
VOLUME_NAME = "foodhub-preprocess-data"

app = modal.App(APP_NAME)

REMOTE_ROOT = "/preprocess"
REMOTE_RECIPES = f"{REMOTE_ROOT}/recipes.csv"
REMOTE_CHECKPOINT = f"{REMOTE_ROOT}/checkpoints/filter_progress.jsonl"
REMOTE_REVIEW = f"{REMOTE_ROOT}/output/recipes_for_review.csv"


def _wait_for_vllm(base_url: str, timeout_seconds: int = 15 * MINUTES) -> None:
    import httpx

    url = f"{base_url.rstrip('/')}/models"
    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=10)
            if response.status_code < 500:
                print(f"vLLM ready at {url}")
                return
        except httpx.HTTPError:
            pass
        print(f"Waiting for vLLM at {url} ...")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for vLLM at {url}")


@app.function(
    image=vllm_image,
    gpu=MODAL_GPU,
    cpu=MODAL_CPU,
    memory=MODAL_MEMORY_MIB,
    timeout=24 * 60 * MINUTES,
    volumes={
        "/root/.cache/huggingface": hf_cache_vol,
        "/root/.cache/vllm": vllm_cache_vol,
        REMOTE_ROOT: data_vol,
    },
    secrets=[],
)
def run_filter_on_modal(
    resume: bool = False,
    limit: int | None = None,
    start_id: int | None = None,
) -> dict:
    import asyncio

    from data_preprocess.csv_utils import load_recipes_csv
    from data_preprocess.openai_review import make_async_openai_reviewer
    from data_preprocess.review_core import (
        collect_flagged_rows,
        load_checkpoint,
        pending_recipe_rows,
        process_pending_pipeline,
        write_review_csv,
    )

    recipes_path = Path(REMOTE_RECIPES)
    checkpoint_path = Path(REMOTE_CHECKPOINT)
    review_path = Path(REMOTE_REVIEW)

    if not recipes_path.exists():
        raise FileNotFoundError(
            f"Missing {REMOTE_RECIPES} on Modal volume. "
            "Run `modal run data_preprocess/modal_app.py` from your machine first."
        )

    cmd = [
        "vllm",
        "serve",
        MODEL_NAME,
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--gpu-memory-utilization",
        str(GPU_MEMORY_UTILIZATION),
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--language-model-only",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--enable-prefix-caching",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--structured-outputs-config",
        '{"backend": "xgrammar"}',
        "--async-scheduling",
        "--no-enforce-eager",
    ]
    print("Starting vLLM:", " ".join(cmd))
    vllm_proc = subprocess.Popen(cmd)
    base_url = f"http://127.0.0.1:{VLLM_PORT}/v1"

    try:
        _wait_for_vllm(base_url)

        review_row, http_client = make_async_openai_reviewer(
            base_url,
            MODEL_NAME,
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            max_connections=IN_FLIGHT,
        )

        df = load_recipes_csv(recipes_path)
        if start_id is not None:
            df = df[df["id"] >= start_id]

        processed = load_checkpoint(checkpoint_path) if resume else {}
        if not resume and checkpoint_path.exists():
            checkpoint_path.unlink()

        pending = pending_recipe_rows(df, processed, limit)

        def on_entry(_row, entry: dict) -> None:
            processed[int(entry["id"])] = entry

        def on_checkpoint_flush() -> None:
            data_vol.commit()

        async def _run() -> None:
            try:
                await process_pending_pipeline(
                    review_row,
                    pending,
                    max_in_flight=IN_FLIGHT,
                    truncate_chars=FIELD_TRUNCATE_CHARS,
                    on_entry=on_entry,
                    checkpoint_path=checkpoint_path,
                    checkpoint_batch=CHECKPOINT_COMMIT_EVERY,
                    on_checkpoint_flush=on_checkpoint_flush,
                    desc="Reviewing recipes (Modal)",
                )
            finally:
                await http_client.aclose()

        asyncio.run(_run())

        flagged = collect_flagged_rows(processed)
        write_review_csv(flagged, review_path)
        data_vol.commit()

        return {
            "processed": len(processed),
            "flagged": sum(1 for e in processed.values() if e.get("needs_review")),
            "pending_this_run": len(pending),
        }
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


def _upload_local_data() -> None:
    if not LOCAL_RECIPES.exists():
        raise FileNotFoundError(f"Missing local recipes CSV: {LOCAL_RECIPES}")

    with data_vol.batch_upload(force=True) as batch:
        batch.put_file(str(LOCAL_RECIPES), "recipes.csv")
        if LOCAL_CHECKPOINT.exists():
            batch.put_file(
                str(LOCAL_CHECKPOINT), "checkpoints/filter_progress.jsonl"
            )
    print("Uploaded recipes (+ checkpoint if present) to Modal volume.")


def _download_results() -> None:
    import subprocess

    LOCAL_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_REVIEW.parent.mkdir(parents=True, exist_ok=True)

    downloads = [
        ("checkpoints/filter_progress.jsonl", LOCAL_CHECKPOINT),
        ("output/recipes_for_review.csv", LOCAL_REVIEW),
    ]
    for remote, local in downloads:
        result = subprocess.run(
            [
                "python",
                "-m",
                "modal",
                "volume",
                "get",
                VOLUME_NAME,
                remote,
                str(local),
                "--force",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode == 0:
            print(f"Downloaded volume:{remote} -> {local}")
        else:
            err = (result.stderr or result.stdout or "").strip()
            print(f"Skip missing/failed download for {remote}: {err or result.returncode}")


@app.local_entrypoint()
def main(
    resume: bool = False,
    limit: int | None = None,
    start_id: int | None = None,
    download_only: bool = False,
    skip_upload: bool = False,
):
    """
    Upload local data, run filter on Modal GPU, download results.

    Examples:
      modal run data_preprocess/modal_app.py --resume
      modal run data_preprocess/modal_app.py --limit 50
      modal run data_preprocess/modal_app.py --download-only
    """
    if download_only:
        _download_results()
        return

    if not skip_upload:
        _upload_local_data()

    print(
        f"Starting Modal filter (gpu={MODAL_GPU}, model={MODEL_NAME}, "
        f"in_flight={IN_FLIGHT}, max_num_seqs={MAX_NUM_SEQS}, "
        f"cpu={MODAL_CPU}, memory_mib={MODAL_MEMORY_MIB}, "
        f"resume={resume}, limit={limit}) ..."
    )
    try:
        stats = run_filter_on_modal.remote(resume=resume, limit=limit, start_id=start_id)
        print("Modal run finished:", json.dumps(stats, indent=2))
    except Exception as exc:
        print(f"Remote run reported an error (checkpoint may still be on volume): {exc}")
    _download_results()
