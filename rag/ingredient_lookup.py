"""Look up USDA ingredient ids in the TextRAG Qdrant `ingredients` collection."""

from __future__ import annotations

from typing import Any, Optional

from rag.components.tools import search_ingredient_hybrid_batch
from rag.ingredient_tokens import name_covers_query

# Long's batch mapper reranked the hybrid top-10. Live mapping used to take
# rank-1 only, which mapped "chicken wing" → frog legs.
QDRANT_CANDIDATE_K = 10


def _tool_fn(tool) -> Any:
    return getattr(tool, "func", tool)


def _payload_id(hit: dict) -> Optional[int]:
    meta = hit.get("metadata") if isinstance(hit, dict) else None
    if not isinstance(meta, dict):
        meta = {}
    raw = meta.get("ID", meta.get("mapped_id"))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _hit_names(hit: dict) -> list[str]:
    meta = hit.get("metadata") if isinstance(hit.get("metadata"), dict) else {}
    return [
        str(hit.get("name") or ""),
        str(meta.get("Name") or ""),
        str(meta.get("Natural Name") or meta.get("NaturalName") or ""),
    ]


def _pick_covering_hit(query: str, hits: list) -> dict | None:
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        if _payload_id(hit) and name_covers_query(query, *_hit_names(hit)):
            return hit
    return None


def lookup_ingredient_hits(
    queries: list[str], k: int = QDRANT_CANDIDATE_K
) -> list[dict[str, Any]]:
    """Hybrid search; keep the first hit whose name covers every query token."""
    cleaned = [str(query or "").strip() for query in queries]
    if not any(cleaned):
        return [{"query": q, "mapped_id": None, "mapped_name": "", "score": None} for q in cleaned]

    search = _tool_fn(search_ingredient_hybrid_batch)
    batches = search(queries=cleaned, k=max(1, k)) or []
    out: list[dict[str, Any]] = []
    for index, query in enumerate(cleaned):
        hits = batches[index] if index < len(batches) else []
        chosen = _pick_covering_hit(query, hits if isinstance(hits, list) else [])
        mapped_id = _payload_id(chosen) if chosen else None
        name = ""
        score = None
        if chosen:
            meta = chosen.get("metadata") if isinstance(chosen.get("metadata"), dict) else {}
            name = str(chosen.get("name") or meta.get("Name") or "")
            score = chosen.get("relevance_score")
        out.append(
            {
                "query": query,
                "mapped_id": mapped_id,
                "mapped_name": name,
                "score": score,
            }
        )
    return out
