#!/usr/bin/env python3
"""Pick LLM endpoint: prefer primary (e.g. primary host Tailscale), else Mac fallback.

Writes selected values into the process environment and, with --export, prints
shell `export` lines for entrypoint.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import httpx


def normalize_openai_base_url(url: str) -> str:
    u = (url or "").strip().rstrip("/")
    if not u:
        return u
    if u.endswith("/v1"):
        return u
    if "model-runner.docker.internal" in u or ":12434" in u:
        if "/engines/" not in u:
            return f"{u}/engines/vllm/v1"
        return f"{u}/v1" if not u.endswith("/v1") else u
    return f"{u}/v1"


def model_ids(payload: object) -> set[str]:
    if not isinstance(payload, dict):
        return set()
    data = payload.get("data") or []
    ids: set[str] = set()
    for item in data:
        if isinstance(item, dict) and item.get("id"):
            ids.add(str(item["id"]))
    return ids


def model_available(ids: set[str], wanted: str) -> bool:
    if not wanted:
        return True
    if not ids:
        # Some servers return 200 with an empty list while still serving one model.
        return True
    if wanted in ids:
        return True
    wanted_l = wanted.lower()
    for mid in ids:
        ml = mid.lower()
        if wanted_l == ml or wanted_l in ml or ml in wanted_l:
            return True
        if wanted_l.removesuffix(":latest") == ml.removesuffix(":latest"):
            return True
    return False


def probe(base_url: str, model_name: str, timeout: float) -> bool:
    url = f"{normalize_openai_base_url(base_url)}/models"
    try:
        response = httpx.get(url, timeout=timeout)
        if response.status_code >= 500:
            print(f"  probe fail {url}: HTTP {response.status_code}", file=sys.stderr)
            return False
        ids = model_ids(response.json())
        ok = model_available(ids, model_name)
        if not ok:
            print(
                f"  probe fail {url}: model {model_name!r} not in {sorted(ids)[:8]}",
                file=sys.stderr,
            )
        else:
            print(f"  probe ok {url} model={model_name!r}", file=sys.stderr)
        return ok
    except Exception as exc:  # noqa: BLE001 — network probe
        print(f"  probe fail {url}: {exc}", file=sys.stderr)
        return False


def wait_until_ready(base_url: str, model_name: str, max_wait: float) -> bool:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        if probe(base_url, model_name, timeout=5.0):
            return True
        time.sleep(3)
    return False


def resolve() -> tuple[str, str, str]:
    primary_url = os.getenv(
        "LLM_PRIMARY_BASE_URL",
        "",
    ).strip()
    primary_model = os.getenv(
        "LLM_PRIMARY_MODEL",
        os.getenv("DESKTOP_LLM_MODEL", "Qwen/Qwen3-4B-AWQ"),
    ).strip()
    fallback_url = os.getenv(
        "LLM_FALLBACK_BASE_URL",
        os.getenv(
            "SMALL_LLM_BASE_URL",
            "http://model-runner.docker.internal:12434/engines/vllm/v1",
        ),
    ).strip()
    fallback_model = os.getenv(
        "LLM_FALLBACK_MODEL",
        os.getenv(
            "MAC_LLM_MODEL",
            "huggingface.co/qwen/qwen3-4b-mlx-4bit:latest",
        ),
    ).strip()

    primary_probe = float(os.getenv("LLM_PRIMARY_PROBE_SECONDS", "8"))
    fallback_wait = float(
        os.getenv("LLM_FALLBACK_WAIT_SECONDS", os.getenv("SERVICE_WAIT_SECONDS", "600"))
    )

    chosen_url = ""
    chosen_model = ""
    source = ""

    if primary_url:
        print(
            f"---> Prefer primary LLM {primary_url} model={primary_model!r} "
            f"(probe ≤{primary_probe}s)",
            file=sys.stderr,
        )
        deadline = time.time() + primary_probe
        while time.time() < deadline:
            if probe(primary_url, primary_model, timeout=min(5.0, primary_probe)):
                chosen_url = normalize_openai_base_url(primary_url)
                chosen_model = primary_model
                source = "primary"
                break
            time.sleep(1.5)
        if not chosen_url:
            print(
                f"---> Primary LLM unavailable; falling back to {fallback_url}",
                file=sys.stderr,
            )

    if not chosen_url:
        print(
            f"---> Using fallback LLM {fallback_url} model={fallback_model!r}",
            file=sys.stderr,
        )
        if not wait_until_ready(fallback_url, fallback_model, fallback_wait):
            raise TimeoutError(
                f"Neither primary nor fallback LLM became ready "
                f"(fallback={fallback_url}, model={fallback_model})"
            )
        chosen_url = normalize_openai_base_url(fallback_url)
        chosen_model = fallback_model
        source = "fallback"

    print(
        json.dumps(
            {
                "llm_source": source,
                "SMALL_LLM_BASE_URL": chosen_url,
                "SMALL_LLM_MODEL_NAME": chosen_model,
            }
        ),
        file=sys.stderr,
    )
    return chosen_url, chosen_model, source


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--export",
        action="store_true",
        help="Print bash export lines for SMALL_LLM_* (and LLM_MODEL_NAME)",
    )
    args = parser.parse_args()

    url, model, _source = resolve()
    os.environ["SMALL_LLM_BASE_URL"] = url
    os.environ["SMALL_LLM_MODEL_NAME"] = model
    os.environ["LLM_MODEL_NAME"] = model

    if args.export:
        # Safe for eval in entrypoint
        def sh_escape(value: str) -> str:
            return "'" + value.replace("'", "'\"'\"'") + "'"

        print(f"export SMALL_LLM_BASE_URL={sh_escape(url)}")
        print(f"export SMALL_LLM_MODEL_NAME={sh_escape(model)}")
        print(f"export LLM_MODEL_NAME={sh_escape(model)}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"resolve_llm failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
