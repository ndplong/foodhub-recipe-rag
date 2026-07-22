#!/usr/bin/env python3
"""Wait for Qdrant + LLM. On primary failure, print fallback `export` lines to stdout
so entrypoint.sh can eval them into the shell before uvicorn starts.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import httpx

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
MAX_WAIT_SECONDS = int(os.getenv("SERVICE_WAIT_SECONDS", "600"))
CONFIRM_SECONDS = int(os.getenv("LLM_CONFIRM_SECONDS", "30"))


def wait_for(name: str, url: str, max_wait: float) -> bool:
    deadline = time.time() + max_wait
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code < 400:
                print(f"{name} is ready: {url}", file=sys.stderr)
                return True
        except httpx.HTTPError:
            pass
        print(f"Waiting for {name} at {url} ...", file=sys.stderr)
        time.sleep(3)
    return False


def force_fallback_exports() -> str:
    print(
        "---> Selected LLM not ready; re-resolving with Mac fallback only",
        file=sys.stderr,
    )
    script = os.path.join(os.path.dirname(__file__), "resolve_llm.py")
    result = subprocess.run(
        [sys.executable, script, "--export", "--force-fallback"],
        check=True,
        capture_output=True,
        text=True,
    )
    if result.stderr:
        print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
    return result.stdout.strip()


def main() -> int:
    if not wait_for("Qdrant", f"{QDRANT_URL}/collections", MAX_WAIT_SECONDS):
        print(f"Timed out waiting for Qdrant at {QDRANT_URL}", file=sys.stderr)
        return 1

    backend = (os.getenv("EMBEDDING_BACKEND") or "local").strip().lower()
    if backend in {"http", "remote", "mac"}:
        embed_url = os.getenv(
            "EMBEDDING_BASE_URL", "http://host.docker.internal:8005"
        ).rstrip("/")
        if not wait_for("Embedding", f"{embed_url}/health", MAX_WAIT_SECONDS):
            print(f"Timed out waiting for embedding at {embed_url}", file=sys.stderr)
            return 1

    llm_url = os.getenv("SMALL_LLM_BASE_URL", "http://vllm:8000/v1").rstrip("/")
    source = os.getenv("LLM_SOURCE", "")

    if wait_for("LLM", f"{llm_url}/models", CONFIRM_SECONDS):
        return 0

    if source == "fallback":
        if not wait_for(
            "LLM", f"{llm_url}/models", max(0, MAX_WAIT_SECONDS - CONFIRM_SECONDS)
        ):
            print(f"Timed out waiting for fallback LLM at {llm_url}", file=sys.stderr)
            return 1
        return 0

    exports = force_fallback_exports()
    # Parse new URL from exports for confirm
    new_url = llm_url
    for line in exports.splitlines():
        if line.startswith("export SMALL_LLM_BASE_URL="):
            raw = line.split("=", 1)[1]
            if raw.startswith("'") and raw.endswith("'"):
                new_url = raw[1:-1].replace("'\"'\"'", "'").rstrip("/")
    if not wait_for("LLM", f"{new_url}/models", MAX_WAIT_SECONDS):
        print(f"Timed out waiting for fallback LLM at {new_url}", file=sys.stderr)
        return 1

    # stdout → eval'd by entrypoint
    if exports:
        print(exports)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
