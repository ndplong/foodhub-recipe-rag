#!/usr/bin/env python3
"""Wait for Qdrant and the selected OpenAI-compatible LLM before inference."""

from __future__ import annotations

import os
import sys
import time

import httpx

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333").rstrip("/")
SMALL_LLM_BASE_URL = os.getenv("SMALL_LLM_BASE_URL", "http://vllm:8000/v1").rstrip("/")
MAX_WAIT_SECONDS = int(os.getenv("SERVICE_WAIT_SECONDS", "600"))


def wait_for(name: str, url: str) -> None:
    deadline = time.time() + MAX_WAIT_SECONDS
    while time.time() < deadline:
        try:
            response = httpx.get(url, timeout=5)
            if response.status_code < 500:
                print(f"{name} is ready: {url}")
                return
        except httpx.HTTPError:
            pass
        print(f"Waiting for {name} at {url} ...")
        time.sleep(5)
    raise TimeoutError(f"Timed out waiting for {name} at {url}")


def main() -> None:
    wait_for("Qdrant", f"{QDRANT_URL}/collections")
    # resolve_llm.py already selected a live endpoint; quick confirm.
    wait_for("LLM", f"{SMALL_LLM_BASE_URL}/models")


if __name__ == "__main__":
    main()
