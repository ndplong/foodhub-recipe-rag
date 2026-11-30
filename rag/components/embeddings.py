"""Embedding backends: local FlagEmbedding (CUDA/CPU) or HTTP (HTTP embedding server)."""

from __future__ import annotations

import logging
import os
import threading
from typing import Any

import httpx
import numpy as np

from config import EMBEDDING_DEVICE, INGREDIENT_EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
EMBEDDING_BASE_URL = os.getenv(
    "EMBEDDING_BASE_URL", "http://host.docker.internal:8005"
).rstrip("/")
EMBEDDING_HTTP_TIMEOUT = float(os.getenv("EMBEDDING_HTTP_TIMEOUT", "120"))
EMBEDDING_MAX_CONCURRENT = max(1, int(os.getenv("EMBEDDING_MAX_CONCURRENT", "1")))
_encode_gate = threading.Semaphore(EMBEDDING_MAX_CONCURRENT)


class HttpBgeM3Client:
    """Drop-in encode() compatible with FlagEmbedding BGEM3FlagModel for our call sites."""

    def __init__(self, base_url: str = EMBEDDING_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=EMBEDDING_HTTP_TIMEOUT)

    def encode(
        self,
        texts: list[str],
        return_dense: bool = True,
        return_sparse: bool = True,
        return_colbert_vecs: bool = False,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if isinstance(texts, str):
            texts = [texts]
        response = self._client.post(
            f"{self.base_url}/v1/embed",
            json={
                "texts": texts,
                "return_dense": return_dense,
                "return_sparse": return_sparse,
                "return_colbert_vecs": return_colbert_vecs,
            },
        )
        response.raise_for_status()
        data = response.json()
        out: dict[str, Any] = {}
        if return_dense:
            out["dense_vecs"] = np.asarray(data["dense_vecs"], dtype=np.float32)
        if return_sparse:
            # FlagEmbedding returns list[dict[str|int, float]]; keys may be str in JSON
            weights = []
            for item in data.get("lexical_weights") or []:
                weights.append({str(k): float(v) for k, v in dict(item).items()})
            out["lexical_weights"] = weights
        if return_colbert_vecs:
            out["colbert_vecs"] = data.get("colbert_vecs")
        return out

    def health(self) -> dict[str, Any]:
        response = self._client.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()


_embedding_model: Any = None


def get_embedding_model():
    """Lazy singleton: local BGE-M3 or HTTP client to HTTP embedding server."""
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model

    if EMBEDDING_BACKEND in {"http", "remote", "mac"}:
        logger.info("Embedding backend=http url=%s", EMBEDDING_BASE_URL)
        print(
            f"---> Embedding via HTTP {EMBEDDING_BASE_URL} "
            f"(max_concurrent={EMBEDDING_MAX_CONCURRENT})",
            flush=True,
        )
        _embedding_model = HttpBgeM3Client(EMBEDDING_BASE_URL)
        return _embedding_model

    from FlagEmbedding import BGEM3FlagModel

    device = EMBEDDING_DEVICE
    use_fp16 = device == "cuda"
    logger.info(
        "Embedding backend=local model=%s device=%s",
        INGREDIENT_EMBEDDING_MODEL_NAME,
        device,
    )
    print(
        f"---> Embedding local {INGREDIENT_EMBEDDING_MODEL_NAME} on {device} "
        f"(max_concurrent={EMBEDDING_MAX_CONCURRENT})",
        flush=True,
    )
    _embedding_model = BGEM3FlagModel(
        INGREDIENT_EMBEDDING_MODEL_NAME,
        use_fp16=use_fp16,
        device=device,
    )
    return _embedding_model


class _LazyEmbeddingProxy:
    """Module-level proxy so `from models import embedding_model` stays valid."""

    def encode(self, *args: Any, **kwargs: Any) -> Any:
        with _encode_gate:
            return get_embedding_model().encode(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(get_embedding_model(), name)


embedding_model = _LazyEmbeddingProxy()
