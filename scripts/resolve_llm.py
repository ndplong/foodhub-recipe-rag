#!/usr/bin/env python3
"""Pick LLM endpoint: prefer primary (primary host), else fallback runtime.

Exports SMALL_LLM_* for entrypoint.sh and keeps LLM_PRIMARY_* / LLM_FALLBACK_*
so the app can fail over again at request time if the desktop LLM drops.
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


def model_available(ids: set[str], wanted: str, *, require_ids: bool = False) -> bool:
    if not wanted:
        return (not require_ids) or bool(ids)
    if not ids:
        # Primary must show a model list; fallback may be warming up with empty data.
        return not require_ids
    if wanted in ids:
        return True
    wanted_l = wanted.lower()
    wanted_base = wanted_l.removesuffix(":latest")
    for mid in ids:
        ml = mid.lower()
        ml_base = ml.removesuffix(":latest")
        if wanted_l == ml or wanted_l in ml or ml in wanted_l:
            return True
        if wanted_base == ml_base:
            return True
        # fallback runtime often returns short names like "qwen3-4b-mlx-4bit"
        if wanted_base.split("/")[-1] in ml or ml.split("/")[-1] in wanted_base:
            return True
    return False


def probe(
    base_url: str,
    model_name: str,
    timeout: float,
    *,
    require_ids: bool = False,
) -> bool:
    url = f"{normalize_openai_base_url(base_url)}/models"
    try:
        response = httpx.get(url, timeout=timeout)
        if response.status_code >= 500:
            print(f"  probe fail {url}: HTTP {response.status_code}", file=sys.stderr)
            return False
        if response.status_code >= 400:
            print(f"  probe fail {url}: HTTP {response.status_code}", file=sys.stderr)
            return False
        ids = model_ids(response.json())
        ok = model_available(ids, model_name, require_ids=require_ids)
        if not ok:
            print(
                f"  probe fail {url}: model {model_name!r} not in {sorted(ids)[:8]}",
                file=sys.stderr,
            )
        else:
            print(f"  probe ok {url} model={model_name!r} ids={sorted(ids)[:4]}", file=sys.stderr)
        return ok
    except Exception as exc:  # noqa: BLE001 — network probe
        print(f"  probe fail {url}: {exc}", file=sys.stderr)
        return False


def wait_until_ready(
    base_url: str,
    model_name: str,
    max_wait: float,
    *,
    require_ids: bool = False,
) -> bool:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        if probe(base_url, model_name, timeout=5.0, require_ids=require_ids):
            return True
        time.sleep(3)
    return False


def endpoint_config() -> dict[str, str]:
    primary_url = os.getenv("LLM_PRIMARY_BASE_URL", "").strip()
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
    return {
        "primary_url": normalize_openai_base_url(primary_url) if primary_url else "",
        "primary_model": primary_model,
        "fallback_url": normalize_openai_base_url(fallback_url),
        "fallback_model": fallback_model,
    }


def resolve(*, force_fallback: bool = False) -> tuple[str, str, str]:
    cfg = endpoint_config()
    primary_url = cfg["primary_url"]
    primary_model = cfg["primary_model"]
    fallback_url = cfg["fallback_url"]
    fallback_model = cfg["fallback_model"]

    primary_probe = float(os.getenv("LLM_PRIMARY_PROBE_SECONDS", "8"))
    fallback_wait = float(
        os.getenv("LLM_FALLBACK_WAIT_SECONDS", os.getenv("SERVICE_WAIT_SECONDS", "600"))
    )

    chosen_url = ""
    chosen_model = ""
    source = ""

    if primary_url and not force_fallback:
        print(
            f"---> Prefer primary LLM {primary_url} model={primary_model!r} "
            f"(probe ≤{primary_probe}s)",
            file=sys.stderr,
        )
        deadline = time.time() + primary_probe
        while time.time() < deadline:
            # require_ids=True so a dead/wrong host that returns {} does not win
            if probe(
                primary_url,
                primary_model,
                timeout=min(3.0, primary_probe),
                require_ids=True,
            ):
                chosen_url = primary_url
                chosen_model = primary_model
                source = "primary"
                break
            time.sleep(1.0)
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
        if not wait_until_ready(
            fallback_url, fallback_model, fallback_wait, require_ids=False
        ):
            # Last try: alternate fallback runtime path /engines/v1
            alt = fallback_url.replace("/engines/vllm/v1", "/engines/v1")
            if alt != fallback_url and wait_until_ready(
                alt, fallback_model, min(60.0, fallback_wait), require_ids=False
            ):
                fallback_url = alt
            else:
                raise TimeoutError(
                    f"Neither primary nor fallback LLM became ready "
                    f"(fallback={fallback_url}, model={fallback_model})"
                )
        chosen_url = fallback_url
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
    parser.add_argument(
        "--force-fallback",
        action="store_true",
        help="Skip primary probe; use fallback only",
    )
    args = parser.parse_args()

    url, model, source = resolve(force_fallback=args.force_fallback)
    cfg = endpoint_config()
    os.environ["SMALL_LLM_BASE_URL"] = url
    os.environ["SMALL_LLM_MODEL_NAME"] = model
    os.environ["LLM_MODEL_NAME"] = model
    os.environ["LLM_SOURCE"] = source

    if args.export:
        def sh_escape(value: str) -> str:
            return "'" + value.replace("'", "'\"'\"'") + "'"

        print(f"export SMALL_LLM_BASE_URL={sh_escape(url)}")
        print(f"export SMALL_LLM_MODEL_NAME={sh_escape(model)}")
        print(f"export LLM_MODEL_NAME={sh_escape(model)}")
        print(f"export LLM_SOURCE={sh_escape(source)}")
        # Keep both endpoints available for runtime failover inside the app
        if cfg["primary_url"]:
            print(f"export LLM_PRIMARY_BASE_URL={sh_escape(cfg['primary_url'])}")
            print(f"export LLM_PRIMARY_MODEL={sh_escape(cfg['primary_model'])}")
        print(f"export LLM_FALLBACK_BASE_URL={sh_escape(cfg['fallback_url'])}")
        print(f"export LLM_FALLBACK_MODEL={sh_escape(cfg['fallback_model'])}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"resolve_llm failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
