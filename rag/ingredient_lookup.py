"""Look up USDA ingredient ids in the TextRAG Qdrant `ingredients` collection."""

from __future__ import annotations

from typing import Any, Optional

from rag.components.tools import search_ingredient_hybrid_batch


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


def lookup_ingredient_hits(queries: list[str], k: int = 1) -> list[dict[str, Any]]:
    """One Qdrant hybrid search per query. Returns mapped_id/name/score dicts."""
    cleaned = [str(query or "").strip() for query in queries]
    if not any(cleaned):
        return [{"query": q, "mapped_id": None, "mapped_name": "", "score": None} for q in cleaned]

    search = _tool_fn(search_ingredient_hybrid_batch)
    batches = search(queries=cleaned, k=max(1, k)) or []
    out: list[dict[str, Any]] = []
    for index, query in enumerate(cleaned):
        hits = batches[index] if index < len(batches) else []
        top = hits[0] if hits else None
        mapped_id = _payload_id(top) if isinstance(top, dict) else None
        name = ""
        score = None
        if isinstance(top, dict):
            meta = top.get("metadata") if isinstance(top.get("metadata"), dict) else {}
            name = str(top.get("name") or meta.get("Name") or "")
            score = top.get("relevance_score")
        out.append(
            {
                "query": query,
                "mapped_id": mapped_id,
                "mapped_name": name,
                "score": score,
            }
        )
    return out
