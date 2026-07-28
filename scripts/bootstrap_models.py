#!/usr/bin/env python3
"""Cache inference models (fastText LID + spaCy + optional local BGE-M3)."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    EMBEDDING_BACKEND,
    EMBEDDING_BASE_URL,
    EMBEDDING_DEVICE,
    HF_HOME,
    INGREDIENT_EMBEDDING_MODEL_NAME,
    LID_MODEL_PATH,
    LID_MODEL_URL,
)

SPACY_MODEL = "en_core_web_sm"


def ensure_lid_model() -> Path:
    """Download Meta fastText language-id model if missing (persists under HF_HOME)."""
    path = Path(LID_MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size > 0:
        print(f"fastText LID model ready: {path}")
        return path

    tmp = path.with_suffix(path.suffix + ".partial")
    print(f"Downloading fastText LID model from {LID_MODEL_URL}")
    print(f" -> {path}")
    try:
        urllib.request.urlretrieve(LID_MODEL_URL, tmp)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    print(f"fastText LID model downloaded ({path.stat().st_size} bytes)")
    return path


def ensure_spacy_model(name: str = SPACY_MODEL) -> str:
    """Download spaCy model if missing (used after deploy / container start)."""
    import spacy

    try:
        spacy.load(name)
        print(f"spaCy model ready: {name}")
        return name
    except OSError:
        pass

    print(f"Downloading spaCy model: {name}")
    from spacy.cli import download

    download(name)
    # Confirm load after install
    spacy.load(name)
    print(f"spaCy model downloaded: {name}")
    return name


def warm_hf_cache() -> None:
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("TRANSFORMERS_CACHE", HF_HOME)

    backend = (EMBEDDING_BACKEND or "local").lower()
    if backend in {"http", "remote", "mac"}:
        print(f"Embedding backend=http — skipping in-container BGE cache ({EMBEDDING_BASE_URL})")
        try:
            import httpx

            r = httpx.get(f"{EMBEDDING_BASE_URL.rstrip('/')}/health", timeout=10)
            print(f"Native embed health: {r.status_code} {r.text[:200]}")
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: native embed not reachable yet: {exc}")
        return

    print(f"Caching embedding model: {INGREDIENT_EMBEDDING_MODEL_NAME} ({EMBEDDING_DEVICE})")
    from FlagEmbedding import BGEM3FlagModel

    BGEM3FlagModel(
        INGREDIENT_EMBEDDING_MODEL_NAME,
        use_fp16=EMBEDDING_DEVICE == "cuda",
        device=EMBEDDING_DEVICE,
    )
    print("Inference model cache ready.")


if __name__ == "__main__":
    ensure_lid_model()
    ensure_spacy_model()
    warm_hf_cache()
