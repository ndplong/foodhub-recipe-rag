#!/usr/bin/env python3
"""Cache inference models (BGE-M3 + shared HF weights for vLLM)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import HF_HOME, INGREDIENT_EMBEDDING_MODEL_NAME  # noqa: E402


def warm_hf_cache() -> None:
    os.environ.setdefault("HF_HOME", HF_HOME)
    os.environ.setdefault("TRANSFORMERS_CACHE", HF_HOME)

    print(f"Caching embedding model: {INGREDIENT_EMBEDDING_MODEL_NAME}")
    from FlagEmbedding import BGEM3FlagModel

    BGEM3FlagModel(INGREDIENT_EMBEDDING_MODEL_NAME, use_fp16=False)
    print("Inference model cache ready.")


if __name__ == "__main__":
    warm_hf_cache()
