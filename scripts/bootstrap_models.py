#!/usr/bin/env python3
"""Cache inference models (fastText LID + BGE-M3)."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    EMBEDDING_DEVICE,
    HF_HOME,
    INGREDIENT_EMBEDDING_MODEL_NAME,
    LID_MODEL_PATH,
    LID_MODEL_URL,
)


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


def warm_hf_cache() -> None:
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("TRANSFORMERS_CACHE", HF_HOME)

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
    warm_hf_cache()
