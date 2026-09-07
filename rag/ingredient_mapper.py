"""Map free-text English ingredient lines to USDA catalog + grams.

Cascade: LLM splits each line into longest→shortest phrases, inverted-index
search ranked by token coverage + BM25 (with head-noun / raw boosts and
method-token penalties), then a tournament LLM judge (one call per node,
≤5 candidates) picks a food id. A second LLM reads the raw line and picks
a USDA foodPortion plus the written quantity (or grams if the line already
states a mass).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, status
from pydantic import BaseModel, Field

from config import DATA_ROOT, INGREDIENTS_CSV
from rag.aisle import aisle_for_mapped_id
from rag.ingredient_units import (
    CATEGORY_MAX_PER_SERVING,
    LIQUID_CATEGORIES,
    MAX_ESTIMATED_SERVINGS,
    SOLID_GRAMS_PER_SERVING,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers):
    _stream = logging.StreamHandler(sys.stderr)
    _stream.setLevel(logging.INFO)
    _stream.setFormatter(logging.Formatter("[ingredient_mapper] %(message)s"))
    logger.addHandler(_stream)

SEARCH_LIMIT = 25
TOURNAMENT_WIDTH = 5
_BM25_K1 = 1.5
_BM25_B = 0.75
_CSV_META_COLUMNS = {
    "id",
    "name",
    "natural name",
    "dietary_tags",
    "portions",
}


@dataclass
class CatalogIngredient:
    id: int
    name: str
    natural_name: str
    portions: list[dict[str, Any]] = field(default_factory=list)
    nutrition: dict[str, float] = field(default_factory=dict)


@dataclass
class InvertedIndex:
    postings: dict[str, list[int]]
    tf: list[dict[str, int]]
    dl: list[int]
    avg_dl: float
    n_docs: int


@dataclass
class CatalogIndex:
    by_id: dict[int, CatalogIngredient]
    rows: list[CatalogIngredient]
    inverted: Optional[InvertedIndex] = None


class PhraseSplitLine(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    phrases: list[str] = Field(
        description="Food-name phrases longest to shortest, no quantities or units."
    )


class PhraseSplitResult(BaseModel):
    lines: list[PhraseSplitLine]


class LineJudgePick(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    mapped_id: int = Field(
        default=-1,
        description="Chosen USDA id from that line's candidate lists, or -1 to reject all.",
    )


class LineJudgeResult(BaseModel):
    lines: list[LineJudgePick]


class LineUnitPick(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    sequence_number: int = Field(
        default=-1,
        description="foodPortions.sequenceNumber of the chosen portion, or -1 if using total_grams.",
    )
    quantity: float = Field(
        default=1.0,
        description="Numeric amount written on the line, else 1.",
    )
    total_grams: float = Field(
        default=-1,
        description="Grams for the whole line when it already states a mass; else -1.",
    )


class LineUnitResult(BaseModel):
    lines: list[LineUnitPick]


def recipe_data_root() -> Path:
    return Path(DATA_ROOT)


def _load_json(name: str) -> Any:
    path = recipe_data_root() / name
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_unit_cache() -> dict:
    raw = _load_json("unit_cache.json")
    return raw if isinstance(raw, dict) else {}


def _parse_portions_cell(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        data = raw
    elif isinstance(raw, str) and raw.strip():
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
    else:
        return []
    if not isinstance(data, list):
        return []
    out: list[dict[str, Any]] = []
    for index, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        modifier = str(
            item.get("modifier") or item.get("unit") or ""
        ).strip()
        if not modifier:
            continue
        try:
            gram_weight = float(
                item.get("gram_weight")
                if item.get("gram_weight") is not None
                else item.get("gramWeight")
                if item.get("gramWeight") is not None
                else item.get("grams")
            )
            amount = float(item.get("amount") or 1.0)
        except (TypeError, ValueError):
            continue
        if gram_weight <= 0 or amount <= 0:
            continue
        try:
            sequence_number = int(
                item.get("sequence_number")
                if item.get("sequence_number") is not None
                else item.get("sequenceNumber")
                if item.get("sequenceNumber") is not None
                else index
            )
        except (TypeError, ValueError):
            sequence_number = index
        out.append(
            {
                "sequence_number": sequence_number,
                "amount": amount,
                "gram_weight": gram_weight,
                "modifier": modifier,
            }
        )
    out.sort(key=lambda item: item["sequence_number"])
    return out


def _nutrition_from_row(row: dict) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, raw in row.items():
        if str(key or "").strip().lower() in _CSV_META_COLUMNS:
            continue
        if raw is None or str(raw).strip() == "":
            continue
        try:
            out[str(key)] = float(raw)
        except (TypeError, ValueError):
            continue
    return out


@lru_cache(maxsize=1)
def load_catalog_index() -> CatalogIndex:
    path = Path(INGREDIENTS_CSV)
    by_id: dict[int, CatalogIngredient] = {}
    rows: list[CatalogIngredient] = []
    if not path.is_file():
        logger.warning("Ingredients CSV missing at %s", path)
        return CatalogIndex(by_id=by_id, rows=rows)
    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            raw_id = row.get("ID") or row.get("id")
            if not raw_id:
                continue
            try:
                fdc_id = int(float(raw_id))
            except (TypeError, ValueError):
                continue
            name = (row.get("Name") or "").strip() or f"ingredient {fdc_id}"
            natural = (row.get("Natural Name") or "").strip() or name
            item = CatalogIngredient(
                id=fdc_id,
                name=name,
                natural_name=natural,
                portions=_parse_portions_cell(row.get("portions")),
                nutrition=_nutrition_from_row(row),
            )
            by_id[fdc_id] = item
            rows.append(item)
    catalog = CatalogIndex(by_id=by_id, rows=rows)
    catalog.inverted = build_inverted_index(rows)
    return catalog


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_PAREN_RE = re.compile(r"\([^)]*\)")
_MATCH_SKIP = {"a", "an", "and", "or", "of", "the", "with", "for", "in", "to", "on"}
# Recipe amount / container words — never treat as food-name tokens (c. = cup).
_MEASURE_SKIP = {
    "c",
    "cup",
    "cups",
    "tsp",
    "tbsp",
    "teaspoon",
    "teaspoons",
    "tablespoon",
    "tablespoons",
    "oz",
    "ounce",
    "ounces",
    "lb",
    "lbs",
    "pound",
    "pounds",
    "g",
    "gram",
    "grams",
    "kg",
    "ml",
    "l",
    "liter",
    "litre",
    "liters",
    "litres",
    "pint",
    "pints",
    "quart",
    "quarts",
    "gallon",
    "gallons",
    "can",
    "cans",
    "jar",
    "jars",
    "package",
    "packages",
    "pkg",
    "bottle",
    "bottles",
    "stick",
    "sticks",
    "stalk",
    "stalks",
    "clove",
    "cloves",
    "slice",
    "slices",
    "piece",
    "pieces",
    "pinch",
    "dash",
}
# Second token of noun–noun pairs that must not peel to a lone hypernym (beet juice → juice).
_PAIR_HEAD_SKIP = {
    "juice",
    "sauce",
    "broth",
    "stock",
    "milk",
    "oil",
    "water",
    "wine",
    "puree",
    "paste",
    "syrup",
    "soup",
    "drink",
    "beverage",
    "cream",
}


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def _stems(token: str) -> set[str]:
    token = str(token or "").lower()
    out = {token}
    if token.endswith("s") and len(token) > 3:
        out.add(token[:-1])
    return out


def parse_query(query: str) -> list[str]:
    """Lowercase, drop parentheticals, tokenize, drop join/measure words, keep order."""
    text = _PAREN_RE.sub(" ", str(query or ""))
    raw = _tokens(text)
    kept = [
        token
        for token in raw
        if token not in _MATCH_SKIP
        and token not in _MEASURE_SKIP
        and not token.isdigit()
    ]
    source = kept or [
        token
        for token in raw
        if not token.isdigit() and token not in _MEASURE_SKIP
    ] or raw
    seen: set[str] = set()
    out: list[str] = []
    for token in source:
        if token in seen:
            continue
        seen.add(token)
        out.append(token)
    return out


def _token_in_index(index: InvertedIndex, token: str) -> bool:
    return any(stem in index.postings for stem in _stems(token))


def _decompound_token(index: InvertedIndex, token: str) -> list[str] | None:
    """
    Split a closed compound into two indexed parts (lemongrass → lemon grass).
    Only when the closed form is absent from the index (or caller forces a retry).
    """
    token = str(token or "").lower()
    if len(token) < 8:
        return None
    for cut in range(3, len(token) - 2):
        left, right = token[:cut], token[cut:]
        if _token_in_index(index, left) and _token_in_index(index, right):
            return [left, right]
    return None


def _force_decompound_rare(index: InvertedIndex, token: str) -> list[str] | None:
    """Decompound a rare in-index token only when it is buried in long product titles."""
    token = str(token or "").lower()
    if len(token) < 8:
        return None
    if _df_for_stems(index, _stems(token)) > 2:
        return None
    return _decompound_token(index, token)


def expand_query_tokens(index: InvertedIndex, query_tokens: list[str]) -> list[str]:
    """Keep closed catalog forms; decompound only when the closed token is missing."""
    out: list[str] = []
    seen: set[str] = set()
    for token in query_tokens:
        if _token_in_index(index, token):
            parts = [token]
        else:
            parts = _decompound_token(index, token) or [token]
        for part in parts:
            if part in seen:
                continue
            seen.add(part)
            out.append(part)
    return out


def _token_is_buried(row: CatalogIngredient, token: str) -> bool:
    """True when the token only appears inside a long multi-token label (soup, cereal)."""
    stems = _stems(token)
    natural = _content_tokens(row.natural_name)
    if any(stems & _stems(part) for part in natural):
        return len(natural) >= 4
    name = _content_tokens(row.name)
    if any(stems & _stems(part) for part in name):
        return len(name) >= 6
    return True


def _index_tokens(row: CatalogIngredient) -> list[str]:
    tokens: list[str] = []
    for text in (row.natural_name, row.name):
        tokens.extend(token for token in _tokens(text) if token not in _MATCH_SKIP)
    return tokens


def build_inverted_index(rows: list[CatalogIngredient]) -> InvertedIndex:
    postings: dict[str, list[int]] = {}
    tfs: list[dict[str, int]] = []
    dls: list[int] = []
    for index, row in enumerate(rows):
        tokens = _index_tokens(row)
        tf: dict[str, int] = {}
        for token in tokens:
            for stem in _stems(token):
                tf[stem] = tf.get(stem, 0) + 1
        tfs.append(tf)
        dls.append(max(len(tokens), 1))
        for stem in tf:
            postings.setdefault(stem, []).append(index)
    n_docs = len(rows)
    avg_dl = (sum(dls) / n_docs) if n_docs else 1.0
    return InvertedIndex(
        postings=postings,
        tf=tfs,
        dl=dls,
        avg_dl=avg_dl or 1.0,
        n_docs=n_docs,
    )


def _ensure_inverted(catalog: CatalogIndex) -> InvertedIndex:
    if catalog.inverted is None or catalog.inverted.n_docs != len(catalog.rows):
        catalog.inverted = build_inverted_index(catalog.rows)
    return catalog.inverted


def _df_for_stems(index: InvertedIndex, stems: set[str]) -> int:
    seen: set[int] = set()
    for stem in stems:
        seen.update(index.postings.get(stem, ()))
    return len(seen)


def _bm25_idf(n_docs: int, df: int) -> float:
    return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def _bm25_tf(tf: float, dl: float, avg_dl: float) -> float:
    denom = tf + _BM25_K1 * (1.0 - _BM25_B + _BM25_B * (dl / avg_dl))
    if denom <= 0:
        return 0.0
    return (tf * (_BM25_K1 + 1.0)) / denom


def _candidate_docs(index: InvertedIndex, query_tokens: list[str]) -> list[int]:
    seen: set[int] = set()
    docs: list[int] = []
    for token in query_tokens:
        for stem in _stems(token):
            for doc_id in index.postings.get(stem, ()):
                if doc_id in seen:
                    continue
                seen.add(doc_id)
                docs.append(doc_id)
    return docs


def _token_coverage(
    index: InvertedIndex,
    doc_id: int,
    query_tokens: list[str],
) -> int:
    tf_map = index.tf[doc_id]
    return sum(
        1
        for token in query_tokens
        if any(tf_map.get(stem, 0) > 0 for stem in _stems(token))
    )


def _bm25_score(
    index: InvertedIndex,
    doc_id: int,
    term_stats: list[tuple[set[str], float]],
) -> float:
    tf_map = index.tf[doc_id]
    dl = index.dl[doc_id]
    score = 0.0
    for stems, idf in term_stats:
        tf = max((tf_map.get(stem, 0) for stem in stems), default=0)
        if tf <= 0:
            continue
        score += idf * _bm25_tf(tf, dl, index.avg_dl)
    return score


def _content_tokens(text: str) -> list[str]:
    return [token for token in _tokens(text) if token not in _MATCH_SKIP]


def _plainness(row: CatalogIngredient) -> float:
    """Higher when natural_name is not a tiny label on a long packaged USDA name."""
    natural_n = len(_content_tokens(row.natural_name))
    name_n = len(_content_tokens(row.name))
    if name_n <= 0:
        return 1.0
    return min(natural_n / name_n, 1.0)


def _name_leads_query(name_tokens: list[str], query_tokens: list[str]) -> bool:
    """USDA titles put the primary food first: Apples,… vs Babyfood, apples,…"""
    if not name_tokens or not query_tokens:
        return False
    first = _stems(name_tokens[0])
    return any(first & _stems(token) for token in query_tokens)


def _ordered_query_span(
    natural_tokens: list[str], query_tokens: list[str]
) -> tuple[bool, int, int]:
    """
    Whether query tokens appear in order in natural_name.
    Returns (matched, window_len, trailing_after_last_query_token).
    """
    if not query_tokens or not natural_tokens:
        return False, 0, 0
    positions: list[int] = []
    start = 0
    for qtoken in query_tokens:
        qstems = _stems(qtoken)
        found = -1
        for idx in range(start, len(natural_tokens)):
            if _stems(natural_tokens[idx]) & qstems:
                found = idx
                break
        if found < 0:
            return False, 0, 0
        positions.append(found)
        start = found + 1
    window = positions[-1] - positions[0] + 1
    trailing = len(natural_tokens) - positions[-1] - 1
    return True, window, trailing


def _phrase_boost(row: CatalogIngredient, query: str, query_tokens: list[str]) -> float:
    q = re.sub(r"\s+", " ", str(query or "").lower()).strip()
    q = _PAREN_RE.sub(" ", q).strip()
    q = re.sub(r"\s+", " ", q)
    natural = str(row.natural_name or "").lower()
    natural_tokens = _content_tokens(natural)
    name_tokens = _content_tokens(row.name)
    plain = _plainness(row)
    query_stems: set[str] = set()
    for token in query_tokens:
        query_stems |= _stems(token)
    name_extras = sum(
        1 for token in name_tokens if not (_stems(token) & query_stems)
    )
    compact = " ".join(query_tokens)
    leads = _name_leads_query(name_tokens, query_tokens)
    boost = 2.0 * plain
    # Prefer official names that start with a query token (USDA primary food first).
    if leads:
        boost += 6.0
    exact_natural = bool(q and q == natural) or bool(compact and compact == natural)
    if exact_natural:
        if leads:
            # Canonical short natural label for a leading USDA title.
            boost += 8.0
        else:
            # Exact natural on a non-leading product title → packaged/brand alias.
            boost -= 2.5 * max(name_extras, 1)
    if query_tokens and natural_tokens:
        head = query_tokens[-1]
        matched, window, trailing = _ordered_query_span(natural_tokens, query_tokens)
        if matched:
            boost += 5.0 / (1.0 + max(window - len(query_tokens), 0))
            if len(query_tokens) >= 2:
                # Multi-token queries: head noun should finish natural
                # ("cooked rice" not "cooked rice noodles").
                boost += 8.0 - 6.0 * trailing
            elif _stems(natural_tokens[-1]) & _stems(head):
                boost += 3.0
        elif any(_stems(head) & _stems(token) for token in natural_tokens):
            boost += 2.0
    # Long descriptive USDA names are normal when the title already leads with the food.
    if not leads:
        boost += 3.0 / (1.0 + name_extras)
    return boost


def _extra_token_penalty(
    index: InvertedIndex,
    row: CatalogIngredient,
    query_tokens: list[str],
) -> float:
    """Penalize unmatched natural_name tokens; rare extras hurt more."""
    query_stems: set[str] = set()
    for token in query_tokens:
        query_stems |= _stems(token)
    penalty = 0.0
    for token in _content_tokens(row.natural_name):
        stems = _stems(token)
        if stems & query_stems:
            continue
        df = _df_for_stems(index, stems)
        penalty += 1.0 + 0.35 * _bm25_idf(index.n_docs, df)
    return penalty


def _jaccard_natural(row: CatalogIngredient, query_tokens: list[str]) -> float:
    query_stems: set[str] = set()
    for token in query_tokens:
        query_stems |= _stems(token)
    doc_stems: set[str] = set()
    for token in _tokens(row.natural_name):
        if token in _MATCH_SKIP:
            continue
        doc_stems |= _stems(token)
    if not query_stems or not doc_stems:
        return 0.0
    return len(query_stems & doc_stems) / len(query_stems | doc_stems)


def _rank_docs_for_tokens(
    catalog: CatalogIndex,
    index: InvertedIndex,
    query: str,
    query_tokens: list[str],
    limit: int,
) -> tuple[list[CatalogIngredient], int, int]:
    """Score + filter by coverage. Returns (hits, candidate_count, min_cov)."""
    if not query_tokens:
        return [], 0, 1
    candidates = _candidate_docs(index, query_tokens)
    term_stats = [
        (_stems(token), _bm25_idf(index.n_docs, _df_for_stems(index, _stems(token))))
        for token in query_tokens
    ]
    scored: list[tuple[int, float, int]] = []
    for doc_id in candidates:
        coverage = _token_coverage(index, doc_id, query_tokens)
        if coverage <= 0:
            continue
        row = catalog.rows[doc_id]
        score = (
            _bm25_score(index, doc_id, term_stats)
            + _phrase_boost(row, query, query_tokens)
            + 1.5 * _jaccard_natural(row, query_tokens)
            - _extra_token_penalty(index, row, query_tokens)
        )
        scored.append((coverage, score, doc_id))
    indexable = sum(1 for token in query_tokens if _token_in_index(index, token))
    min_cov = 2 if len(query_tokens) >= 2 and indexable >= 2 else 1
    filtered = [item for item in scored if item[0] >= min_cov]
    ranked = sorted(filtered, key=lambda item: (-item[0], -item[1], item[2]))
    kept = [catalog.rows[doc_id] for _cov, _score, doc_id in ranked[: max(0, limit)]]
    return kept, len(candidates), min_cov


def search_catalog_ilike(
    catalog: CatalogIndex,
    query: str,
    limit: int = SEARCH_LIMIT,
) -> list[CatalogIngredient]:
    """Parse → tokenize → inverted-index candidates → coverage + BM25 rank → top hits."""
    raw_tokens = parse_query(query)
    if not raw_tokens:
        return []
    index = _ensure_inverted(catalog)
    query_tokens = expand_query_tokens(index, raw_tokens)
    kept, used_tokens, candidate_count, min_cov = _search_token_span(
        catalog, index, query, query_tokens, limit
    )
    # Rare closed token only buried in long titles (lemongrass soup) → try open compound.
    if len(raw_tokens) == 1:
        token = raw_tokens[0]
        primary = [row for row in kept if not _token_is_buried(row, token)]
        if not primary:
            parts = _force_decompound_rare(index, token)
            if parts and parts != [token]:
                alt, alt_tokens, alt_cand, alt_cov = _search_token_span(
                    catalog, index, query, parts, limit
                )
                if alt:
                    kept, used_tokens, candidate_count, min_cov = (
                        alt,
                        alt_tokens,
                        alt_cand,
                        alt_cov,
                    )
    logger.info(
        "catalog search %r tokens=%s candidates=%s kept=%s min_cov=%s: %s",
        query,
        used_tokens,
        candidate_count,
        len(kept),
        min_cov,
        _food_labels(kept) or "(none)",
    )
    return kept


def _search_token_span(
    catalog: CatalogIndex,
    index: InvertedIndex,
    query: str,
    query_tokens: list[str],
    limit: int,
) -> tuple[list[CatalogIngredient], list[str], int, int]:
    known = [token for token in query_tokens if _token_in_index(index, token)]
    unknown = [token for token in query_tokens if not _token_in_index(index, token)]
    if unknown and len(known) >= 2:
        min_len = 2
    elif len(known) == 2 and not _looks_like_prep_modifier(known[0]):
        min_len = 2
    else:
        min_len = 1
    kept: list[CatalogIngredient] = []
    used_tokens = known or query_tokens
    min_cov = 1
    candidate_count = 0
    span = known or query_tokens
    for start in range(len(span)):
        sub = span[start:]
        if len(sub) < min_len:
            break
        kept, candidate_count, min_cov = _rank_docs_for_tokens(
            catalog, index, query, sub, limit
        )
        used_tokens = sub
        if kept:
            break
    return kept, used_tokens, candidate_count, min_cov


def normalize_phrases(phrases: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in phrases:
        phrase = _PAREN_RE.sub(" ", str(raw or "").lower())
        phrase = re.sub(r"\s+", " ", phrase).strip()
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        out.append(phrase)
    out.sort(key=len, reverse=True)
    return out


def _looks_like_prep_modifier(token: str) -> bool:
    """Heuristic prep/state word (sliced/chopped/ground) — not a food dictionary."""
    token = str(token or "").lower()
    return len(token) > 4 and (token.endswith("ed") or token.endswith("ing"))


def expand_nested_phrases(phrases: list[str], raw: str = "") -> list[str]:
    """Ensure longest→shortest peels so size/color prefixes do not block search."""
    expanded: list[str] = list(phrases)
    for phrase in phrases:
        tokens = parse_query(phrase)
        if len(tokens) >= 3:
            for length in range(len(tokens) - 1, 0, -1):
                expanded.append(" ".join(tokens[-length:]))
        elif len(tokens) == 2 and _looks_like_prep_modifier(tokens[0]):
            # sliced beets → beets; do not peel beet juice → juice.
            expanded.append(tokens[1])
    if raw:
        expanded.extend(_fallback_phrases_from_line(raw))
    expanded = normalize_phrases(expanded)
    # Drop singles that belong to a noun + generic-head pair (beet juice),
    # but keep peels like chicken from chicken wing / chile from red chile.
    kept: list[str] = []
    locked: set[str] = set()
    for phrase in expanded:
        tokens = parse_query(phrase)
        if len(tokens) == 2 and tokens[1] in _PAIR_HEAD_SKIP:
            locked.update(tokens)
    for phrase in expanded:
        tokens = parse_query(phrase)
        if len(tokens) == 1 and tokens[0] in locked:
            continue
        kept.append(phrase)
    return normalize_phrases(kept)


def _phrase_fit_score(phrases: list[str], raw: str) -> float:
    """Fraction of phrase tokens that appear on the raw line (stem-aware)."""
    line_tokens = parse_query(raw)
    if not phrases or not line_tokens:
        return 0.0
    scores: list[float] = []
    for phrase in phrases:
        phrase_tokens = parse_query(phrase)
        if not phrase_tokens:
            continue
        hit = 0
        for token in phrase_tokens:
            stems = _stems(token)
            if any(stems & _stems(line_token) for line_token in line_tokens):
                hit += 1
        scores.append(hit / len(phrase_tokens))
    return sum(scores) / len(scores) if scores else 0.0


def _fallback_phrases_from_line(raw: str) -> list[str]:
    tokens = parse_query(raw)
    if not tokens:
        return []
    phrases = [" ".join(tokens)]
    if len(tokens) >= 3:
        phrases.append(" ".join(tokens[-2:]))
        phrases.append(tokens[-1])
    elif len(tokens) == 2 and _looks_like_prep_modifier(tokens[0]):
        phrases.append(tokens[1])
    return normalize_phrases(phrases)


def align_phrase_splits(
    lines: list[str],
    split_lines: list[PhraseSplitLine],
) -> list[list[str]]:
    """
    Map LLM phrase groups onto raw lines by content fit.

    Models often shift line_index (phrases for line N land on N-1). Prefer
    groups whose tokens actually appear on the line; fall back to line tokens.
    """
    groups: list[list[str]] = [
        normalize_phrases([str(p) for p in item.phrases]) for item in split_lines
    ]
    n = len(lines)
    out: list[list[str]] = [[] for _ in range(n)]
    if not groups:
        return [_fallback_phrases_from_line(raw) for raw in lines]

    # Prefer declared line_index when it fits; collect leftovers for reassignment.
    unused: list[list[str]] = []
    claimed: set[int] = set()
    for item, phrases in zip(split_lines, groups):
        if not phrases:
            continue
        idx = int(item.line_index)
        if 0 <= idx < n and idx not in claimed and _phrase_fit_score(phrases, lines[idx]) >= 0.8:
            out[idx] = phrases
            claimed.add(idx)
        else:
            unused.append(phrases)

    # Also try leftover groups / never-claimed groups by best fit.
    for phrases in unused:
        best_idx = -1
        best_score = 0.79
        for idx, raw in enumerate(lines):
            if idx in claimed:
                continue
            score = _phrase_fit_score(phrases, raw)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0:
            out[best_idx] = phrases
            claimed.add(best_idx)

    # Positional rescue: same-length responses that still left gaps.
    if len(groups) == n:
        for idx, raw in enumerate(lines):
            if out[idx]:
                continue
            candidate = groups[idx]
            if candidate and _phrase_fit_score(candidate, raw) >= 0.8:
                out[idx] = candidate

    for idx, raw in enumerate(lines):
        if not out[idx]:
            out[idx] = _fallback_phrases_from_line(raw)
        # Drop phrases that still do not belong on this line.
        kept = [
            phrase
            for phrase in out[idx]
            if _phrase_fit_score([phrase], raw) >= 0.8
        ]
        out[idx] = kept or _fallback_phrases_from_line(raw)
    return out


def apply_adaptive_clamps(
    items: list[dict[str, Any]],
    estimated_servings: Optional[int] = None,
) -> tuple[list[dict[str, Any]], int]:
    solid_weight = sum(
        float(item.get("total_grams") or 0)
        for item in items
        if item.get("category") not in LIQUID_CATEGORIES
    )
    if estimated_servings and estimated_servings > 0:
        servings = estimated_servings
    else:
        servings = max(1, round(solid_weight / SOLID_GRAMS_PER_SERVING))
    servings = min(int(servings), MAX_ESTIMATED_SERVINGS)

    mapped: list[dict[str, Any]] = []
    for item in items:
        max_allowed = CATEGORY_MAX_PER_SERVING.get(item.get("category"), 300) * servings
        grams = min(float(item.get("total_grams") or 0), max_allowed)
        mapped.append(
            {
                "mapped_id": item["mapped_id"],
                "mapped_name": item["mapped_name"],
                "quantity": item.get("quantity"),
                "unit": item.get("unit") or "",
                "total_grams": round(grams, 2),
                "grams_per_serving": round(grams / servings, 2),
                "aisle": aisle_for_mapped_id(item.get("mapped_id")),
            }
        )
    return mapped, servings


def category_for_mapped_id(ing_id: int) -> str:
    registry = load_unit_cache()
    props = registry.get(str(ing_id)) or {}
    category = props.get("category")
    return str(category) if category else "produce_medium"


def portion_label(portion: dict[str, Any]) -> str:
    return str(portion.get("modifier") or portion.get("unit") or "").strip()


def portion_grams(portion: dict[str, Any]) -> float:
    raw = portion.get("gram_weight")
    if raw is None:
        raw = portion.get("grams")
    return float(raw)


def find_portion_by_sequence(
    portions: list[dict[str, Any]], sequence_number: int | None
) -> dict[str, Any] | None:
    if sequence_number is None or sequence_number < 0:
        return None
    for item in portions:
        try:
            if int(item.get("sequence_number")) == int(sequence_number):
                return item
        except (TypeError, ValueError):
            continue
    return None


def grams_from_portion(
    portion: dict[str, Any] | None,
    *,
    quantity: float = 1.0,
    total_grams: float | None = None,
) -> tuple[float, float, str] | None:
    """Return (grams, quantity, unit). total_grams wins when the unit LLM set a mass."""
    if total_grams is not None:
        grams = float(total_grams)
        return grams, grams, "g"
    if portion is None:
        return None
    qty = float(quantity) if quantity else 1.0
    amount = float(portion.get("amount") or 1.0) or 1.0
    grams = qty * (portion_grams(portion) / amount)
    return grams, qty, portion_label(portion)


def _implied_grams(quantity: float, portion: dict[str, Any]) -> float:
    amount = float(portion.get("amount") or 1.0) or 1.0
    qty = float(quantity) if quantity else 1.0
    return qty * (portion_grams(portion) / amount)


def _format_portion(item: dict[str, Any]) -> str:
    amount = float(item.get("amount") or 1.0) or 1.0
    gram_weight = portion_grams(item)
    return (
        f"sequence_number={item.get('sequence_number')} "
        f"amount={item.get('amount')} "
        f"gram_weight={gram_weight} "
        f"modifier={portion_label(item)!r} "
        f"grams_per_amount={round(gram_weight / amount, 1)}"
    )


def _clip(text: str, limit: int = 72) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _food_label(row: CatalogIngredient) -> str:
    return f"{row.id} {_clip(row.natural_name or row.name, 48)}"


def _food_labels(rows: list[CatalogIngredient]) -> str:
    return "; ".join(_food_label(row) for row in rows)


def _format_candidate(row: CatalogIngredient) -> str:
    return (
        f"    id={row.id} {_clip(row.natural_name or row.name, 40)} | "
        f"{_clip(row.name, 56)}"
    )


def format_judge_prompt_body(jobs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for job in jobs:
        lines = [f"LINE {job['line_index']}: {_clip(job['raw'], 96)!r}"]
        for group in job["phrases"]:
            phrase = group["phrase"]
            candidates: list[CatalogIngredient] = group["candidates"]
            if not candidates:
                lines.append(f"  phrase {phrase!r}: none")
                continue
            lines.append(f"  phrase {phrase!r}:")
            lines.extend(_format_candidate(row) for row in candidates)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# Measurement abbreviations only (not food vocabulary).
_UNIT_ALIASES: dict[str, set[str]] = {
    "tsp": {"tsp", "teaspoon", "teaspoons"},
    "teaspoon": {"tsp", "teaspoon", "teaspoons"},
    "teaspoons": {"tsp", "teaspoon", "teaspoons"},
    "tbsp": {"tbsp", "tablespoon", "tablespoons"},
    "tablespoon": {"tbsp", "tablespoon", "tablespoons"},
    "tablespoons": {"tbsp", "tablespoon", "tablespoons"},
    "cup": {"cup", "cups"},
    "cups": {"cup", "cups"},
    "oz": {"oz", "ounce", "ounces"},
    "ounce": {"oz", "ounce", "ounces"},
    "ounces": {"oz", "ounce", "ounces"},
    "lb": {"lb", "lbs", "pound", "pounds"},
    "pound": {"lb", "lbs", "pound", "pounds"},
    "pounds": {"lb", "lbs", "pound", "pounds"},
    "g": {"g", "gram", "grams"},
    "gram": {"g", "gram", "grams"},
    "grams": {"g", "gram", "grams"},
}

# Household volume → teaspoons (measurement math only).
_VOLUME_TO_TSP: dict[str, float] = {
    "tsp": 1.0,
    "teaspoon": 1.0,
    "teaspoons": 1.0,
    "tbsp": 3.0,
    "tablespoon": 3.0,
    "tablespoons": 3.0,
    "cup": 48.0,
    "cups": 48.0,
    "floz": 6.0,  # 1 fl oz = 2 tbsp
}

_WRITTEN_QTY_RE = re.compile(
    r"^\s*(?:"
    r"(?P<mixed>(?P<whole>\d+)\s+(?P<mnum>\d+)\s*/\s*(?P<mden>\d+))"
    r"|(?P<frac>(?P<num>\d+)\s*/\s*(?P<den>\d+))"
    r"|(?P<dec>\d+\.\d+)"
    r"|(?P<int>\d+)"
    r")"
)


def parse_written_quantity(raw: str) -> Optional[float]:
    """Parse a leading recipe amount, including fractions like 1/8 or 1 1/2."""
    match = _WRITTEN_QTY_RE.match(str(raw or ""))
    if not match:
        return None
    if match.group("mixed"):
        return float(match.group("whole")) + (
            float(match.group("mnum")) / float(match.group("mden"))
        )
    if match.group("frac"):
        den = float(match.group("den"))
        if den == 0:
            return None
        return float(match.group("num")) / den
    if match.group("dec"):
        return float(match.group("dec"))
    if match.group("int"):
        return float(match.group("int"))
    return None


def _unit_forms(token: str) -> set[str]:
    token = str(token or "").lower()
    forms = {token}
    forms |= _stems(token)
    forms |= _UNIT_ALIASES.get(token, set())
    return forms


def _volume_unit_token(text: str) -> Optional[str]:
    lower = str(text or "").lower()
    if "fl oz" in lower or "fluid ounce" in lower or "fluid ounces" in lower:
        return "floz"
    for token in _tokens(_PAREN_RE.sub(" ", text)):
        if token in _VOLUME_TO_TSP:
            return token
        for alias, forms in _UNIT_ALIASES.items():
            if alias in _VOLUME_TO_TSP and token in forms:
                return alias
    return None


def _portion_overlap(raw: str, portion: dict[str, Any]) -> int:
    # Keep parenthetical prep words (chopped) — they help pick the right cup form.
    line_forms: set[str] = set()
    for token in _tokens(raw):
        if token in _MATCH_SKIP:
            continue
        line_forms |= _unit_forms(token)
    score = 0
    for token in _tokens(portion_label(portion)):
        if token in _MATCH_SKIP:
            continue
        if line_forms & _unit_forms(token):
            score += 1
    return score


def repair_unit_choice(
    raw: str,
    ingredient: CatalogIngredient,
    sequence_number: int,
    quantity: float,
) -> tuple[int, float]:
    """
    Prefer a USDA portion whose modifier matches the line's unit.
    If the line names a volume unit absent from portions (tbsp vs tsp/cup only),
    pick the closest volume portion and scale quantity by teaspoon equivalents.
    """
    portions = list(ingredient.portions or [])
    if sequence_number < 0 or not portions:
        return sequence_number, quantity
    chosen = find_portion_by_sequence(portions, sequence_number)
    line_volume = _volume_unit_token(raw)
    best = max(
        portions,
        key=lambda item: (
            _portion_overlap(raw, item),
            -abs(int(item.get("sequence_number") or 0) - sequence_number),
        ),
    )
    if chosen is None or (
        _portion_overlap(raw, chosen) == 0 and _portion_overlap(raw, best) > 0
    ):
        sequence_number = int(best.get("sequence_number") or sequence_number)
        chosen = best
        quantity = float(quantity)

    if line_volume is None:
        return sequence_number, quantity

    # Line has a volume word: ensure we use a volume portion and convert scale.
    volume_portions = [
        item for item in portions if _volume_unit_token(portion_label(item))
    ]
    if not volume_portions:
        return sequence_number, quantity

    def volume_key(item: dict[str, Any]) -> tuple[int, float, int]:
        overlap = _portion_overlap(raw, item)
        portion_volume = _volume_unit_token(portion_label(item)) or line_volume
        ratio = abs(
            math.log(
                max(_VOLUME_TO_TSP[line_volume], 1e-6)
                / max(_VOLUME_TO_TSP.get(portion_volume, 1.0), 1e-6)
            )
        )
        return (-overlap, ratio, int(item.get("sequence_number") or 0))

    target = min(volume_portions, key=volume_key)
    target_seq = int(target.get("sequence_number") or sequence_number)
    target_volume = _volume_unit_token(portion_label(target))
    if target_volume and target_volume != line_volume:
        quantity = float(quantity) * (
            _VOLUME_TO_TSP[line_volume] / _VOLUME_TO_TSP[target_volume]
        )
    return target_seq, quantity


def normalize_unit_pick(
    raw: str,
    ingredient: CatalogIngredient,
    sequence_number: int,
    quantity: float,
    total_grams: Optional[float],
) -> tuple[int, float, Optional[float]]:
    """
    Prefer the number written on the line; if the line names a household volume
    but the model took the mass path, switch to a volume portion (+ convert).
    """
    written = parse_written_quantity(raw)
    if written is not None:
        quantity = written
    line_volume = _volume_unit_token(raw)
    portions = list(ingredient.portions or [])
    if line_volume and portions:
        volume_portions = [
            item for item in portions if _volume_unit_token(portion_label(item))
        ]
        if volume_portions and (
            sequence_number < 0 or find_portion_by_sequence(portions, sequence_number) is None
        ):
            seed = max(
                volume_portions,
                key=lambda item: _portion_overlap(raw, item),
            )
            sequence_number = int(seed.get("sequence_number") or 1)
            total_grams = None
        elif line_volume and sequence_number >= 0:
            total_grams = None
    if sequence_number >= 0:
        sequence_number, quantity = repair_unit_choice(
            raw, ingredient, sequence_number, quantity
        )
        total_grams = None
    return sequence_number, quantity, total_grams


def format_unit_prompt_body(jobs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for job in jobs:
        ingredient: CatalogIngredient = job["ingredient"]
        raw = str(job["raw"])
        lines = [
            f"LINE {job['line_index']}: {_clip(raw, 96)!r}",
            f"  id={ingredient.id} {_clip(ingredient.natural_name or ingredient.name)}",
            "  portions (amount=USDA serving size, NOT the recipe quantity):",
        ]
        if ingredient.portions:
            ordered = sorted(
                ingredient.portions,
                key=lambda item: (
                    -_portion_overlap(raw, item),
                    int(item.get("sequence_number") or 0),
                ),
            )
            lines.extend(f"    {_format_portion(item)}" for item in ordered)
        else:
            lines.append("    none")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def llm_split_phrases(lines: list[str]) -> list[list[str]]:
    from rag.components.models import mapping_llm
    from rag.components.prompts import ingredient_phrase_split_prompt

    numbered = "\n".join(f"{index}: {line}" for index, line in enumerate(lines))
    chain = ingredient_phrase_split_prompt | mapping_llm.with_structured_output(
        PhraseSplitResult, method="json_schema", strict=True
    )
    result: PhraseSplitResult = chain.invoke({"numbered_lines": numbered})
    by_index = {
        int(item.line_index): [str(p) for p in item.phrases] for item in result.lines
    }
    aligned = align_phrase_splits(lines, list(result.lines))
    for index, raw in enumerate(lines):
        logger.info(
            "split line=%s raw=%r llm_phrases=%s used=%s",
            index,
            raw,
            by_index.get(index, []),
            aligned[index] if index < len(aligned) else [],
        )
    return aligned


def _candidate_chunks(
    candidates: list[CatalogIngredient], width: int = TOURNAMENT_WIDTH
) -> list[list[CatalogIngredient]]:
    width = max(1, int(width))
    return [candidates[index : index + width] for index in range(0, len(candidates), width)]


def _bracket_job(
    raw: str, phrase: str, candidates: list[CatalogIngredient], line_index: int
) -> dict[str, Any]:
    return {
        "line_index": line_index,
        "raw": raw,
        "phrases": [{"phrase": phrase, "candidates": candidates}],
    }


def _llm_judge_batch(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    from rag.components.models import mapping_llm
    from rag.components.prompts import ingredient_cascade_judge_prompt

    if not jobs:
        return []
    chain = ingredient_cascade_judge_prompt | mapping_llm.with_structured_output(
        LineJudgeResult, method="json_schema", strict=True
    )
    result: LineJudgeResult = chain.invoke(
        {"candidate_body": format_judge_prompt_body(jobs)}
    )
    by_index = {item.line_index: item for item in result.lines}
    picks: list[Optional[int]] = []
    for job in jobs:
        item = by_index.get(job["line_index"])
        candidates: list[CatalogIngredient] = []
        if job["phrases"]:
            candidates = list(job["phrases"][0]["candidates"])
        if item is None or item.mapped_id < 0:
            logger.info(
                "judge node line=%s raw=%r phrase=%r n=%s pick=reject candidates=%s",
                job["line_index"],
                job["raw"],
                job["phrases"][0]["phrase"] if job["phrases"] else "",
                len(candidates),
                _food_labels(candidates) or "(none)",
            )
            picks.append(None)
            continue
        allowed = _allowed_ids(job)
        mapped_id = int(item.mapped_id)
        chosen = allowed.get(mapped_id)
        if chosen is None:
            logger.info(
                "judge node line=%s raw=%r pick=%s not in node candidates candidates=%s",
                job["line_index"],
                job["raw"],
                mapped_id,
                _food_labels(candidates) or "(none)",
            )
            picks.append(None)
            continue
        logger.info(
            "judge node line=%s raw=%r phrase=%r n=%s pick=%s",
            job["line_index"],
            job["raw"],
            job["phrases"][0]["phrase"] if job["phrases"] else "",
            len(candidates),
            _food_label(chosen),
        )
        picks.append(mapped_id)
    return picks


def tournament_pick_id(
    raw: str,
    phrase: str,
    candidates: list[CatalogIngredient],
    judge_batch: Callable[[list[dict[str, Any]]], list[Optional[int]]],
    width: int = TOURNAMENT_WIDTH,
) -> Optional[int]:
    """Reduce catalog hits to one id. Each LLM node sees at most `width` foods."""
    if not candidates:
        logger.info("tournament %r phrase=%r empty candidates", raw, phrase)
        return None
    if len(candidates) == 1:
        # Still ask the judge — a lone weak hit (e.g. dish containing the word) may be reject.
        logger.info(
            "tournament %r phrase=%r single candidate %s call=1",
            raw,
            phrase,
            _food_label(candidates[0]),
        )
        node_picks = judge_batch([_bracket_job(raw, phrase, candidates, 0)])
        return node_picks[0] if node_picks else None
    by_id = {row.id: row for row in candidates}
    chunks = _candidate_chunks(candidates, width)
    logger.info(
        "tournament %r phrase=%r round n=%s nodes=%s sizes=%s",
        raw,
        phrase,
        len(candidates),
        len(chunks),
        [len(chunk) for chunk in chunks],
    )
    picks: list[Optional[int]] = []
    for index, chunk in enumerate(chunks):
        logger.info(
            "tournament %r phrase=%r node=%s/%s n=%s call=1",
            raw,
            phrase,
            index + 1,
            len(chunks),
            len(chunk),
        )
        node_picks = judge_batch([_bracket_job(raw, phrase, chunk, index)])
        picks.append(node_picks[0] if node_picks else None)
    winners: list[CatalogIngredient] = []
    seen: set[int] = set()
    for mapped_id in picks:
        if mapped_id is None or mapped_id not in by_id or mapped_id in seen:
            continue
        seen.add(mapped_id)
        winners.append(by_id[mapped_id])
    logger.info(
        "tournament %r phrase=%r winners=%s",
        raw,
        phrase,
        _food_labels(winners) or "(none)",
    )
    if not winners:
        return None
    if len(winners) == 1 or len(chunks) == 1:
        logger.info(
            "tournament %r phrase=%r decided %s",
            raw,
            phrase,
            _food_label(winners[0]),
        )
        return winners[0].id
    return tournament_pick_id(raw, phrase, winners, judge_batch, width=width)


def llm_judge_lines(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    picks: list[Optional[int]] = []
    for job in jobs:
        chosen: Optional[int] = None
        raw = str(job["raw"])
        logger.info("judge line=%s raw=%r", job["line_index"], raw)
        for group in job["phrases"]:
            candidates: list[CatalogIngredient] = group["candidates"]
            phrase = str(group["phrase"])
            if not candidates:
                logger.info("judge line=%s phrase=%r no catalog hits, skip", job["line_index"], phrase)
                continue
            logger.info(
                "judge line=%s try phrase=%r hits=%s",
                job["line_index"],
                phrase,
                len(candidates),
            )
            chosen = tournament_pick_id(raw, phrase, candidates, _llm_judge_batch)
            if chosen is not None:
                by_id = {row.id: row for row in candidates}
                logger.info(
                    "judge line=%s chose phrase=%r food=%s",
                    job["line_index"],
                    phrase,
                    _food_label(by_id[chosen]) if chosen in by_id else str(chosen),
                )
                break
            logger.info("judge line=%s phrase=%r rejected, try shorter", job["line_index"], phrase)
        if chosen is None:
            logger.info("judge line=%s raw=%r failed all phrases", job["line_index"], raw)
        picks.append(chosen)
    return picks


def llm_unit_lines(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    if not jobs:
        return []
    from rag.components.models import mapping_llm
    from rag.components.prompts import ingredient_unit_judge_prompt

    chain = ingredient_unit_judge_prompt | mapping_llm.with_structured_output(
        LineUnitResult, method="json_schema", strict=True
    )
    picks: list[Optional[int]] = []
    # One LLM call per line so a mass line cannot bleed into a count line.
    for job in jobs:
        ingredient: CatalogIngredient = job["ingredient"]
        result: LineUnitResult = chain.invoke(
            {"portion_body": format_unit_prompt_body([job])}
        )
        by_index = {item.line_index: item for item in result.lines}
        item = by_index.get(job["line_index"])
        if item is None and result.lines:
            item = result.lines[0]
        if item is not None:
            try:
                job["quantity"] = float(item.quantity or 1.0)
            except (TypeError, ValueError):
                job["quantity"] = 1.0
            try:
                grams = float(item.total_grams)
            except (TypeError, ValueError):
                grams = -1
            # Mass path only when sequence is rejected. Never let total_grams
            # override a chosen portion (model often fills both by mistake).
            if item.sequence_number >= 0:
                job["total_grams"] = None
            else:
                job["total_grams"] = grams if grams >= 0 else None
        if item is None or (item.sequence_number < 0 and job.get("total_grams") is None):
            logger.info(
                "unit line=%s raw=%r food=%s pick=reject",
                job["line_index"],
                job["raw"],
                _food_label(ingredient),
            )
            picks.append(None)
            continue
        seq = int(item.sequence_number)
        qty = float(job.get("quantity") or 1.0)
        total_grams = job.get("total_grams")
        seq, qty, total_grams = normalize_unit_pick(
            str(job["raw"]), ingredient, seq, qty, total_grams
        )
        job["quantity"] = qty
        job["total_grams"] = total_grams
        portion = find_portion_by_sequence(ingredient.portions, seq)
        if seq >= 0 and portion is None:
            logger.info(
                "unit line=%s raw=%r food=%s seq=%s missing portion",
                job["line_index"],
                job["raw"],
                _food_label(ingredient),
                seq,
            )
            picks.append(None)
            continue
        logger.info(
            "unit line=%s raw=%r food=%s seq=%s qty=%s total_grams=%s portion=%r implied_grams=%s",
            job["line_index"],
            job["raw"],
            _food_label(ingredient),
            seq,
            qty,
            job.get("total_grams"),
            portion_label(portion) if portion else None,
            round(_implied_grams(qty, portion), 1) if portion else None,
        )
        picks.append(seq if seq >= 0 else None)
    return picks


def _allowed_ids(job: dict[str, Any]) -> dict[int, CatalogIngredient]:
    found: dict[int, CatalogIngredient] = {}
    for group in job["phrases"]:
        for row in group["candidates"]:
            found[row.id] = row
    return found


def _chosen_phrase(job: dict[str, Any], mapped_id: int) -> str:
    for group in job["phrases"]:
        if any(row.id == mapped_id for row in group["candidates"]):
            return str(group["phrase"])
    return ""


def map_ingredient_lines(
    lines: list[str],
    estimated_servings: Optional[int] = None,
    ner: Optional[list[str]] = None,
    catalog: Optional[CatalogIndex] = None,
    require_all: bool = True,
    split_fn: Optional[Callable[[list[str]], list[list[str]]]] = None,
    judge_fn: Optional[Callable[[list[dict[str, Any]]], list[Optional[int]]]] = None,
    unit_fn: Optional[Callable[[list[dict[str, Any]]], list[Optional[int]]]] = None,
) -> tuple[list[str], list[str], list[dict[str, Any]], int]:
    del ner  # kept for callers; cascade does not use dataset NER as an id source
    cleaned = [str(line).strip() for line in lines if str(line).strip()]
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one ingredient line is required",
        )
    logger.info("map ingredients lines=%s", cleaned)

    if catalog is None:
        catalog = load_catalog_index()

    splitter = split_fn or llm_split_phrases
    judge = judge_fn or llm_judge_lines
    unit_picker = unit_fn or llm_unit_lines

    try:
        phrase_lists = splitter(cleaned)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ingredient split failed: {exc}",
        ) from exc
    while len(phrase_lists) < len(cleaned):
        phrase_lists.append([])

    phrase_cache: dict[str, list[CatalogIngredient]] = {}
    jobs: list[dict[str, Any]] = []
    for index, raw in enumerate(cleaned):
        llm_or_split = list(phrase_lists[index] or [])
        phrases = expand_nested_phrases(llm_or_split, raw)
        if splitter is not llm_split_phrases:
            logger.info(
                "split line=%s raw=%r llm_phrases=%s used=%s",
                index,
                raw,
                llm_or_split,
                phrases,
            )
        groups = []
        for phrase in phrases:
            if phrase not in phrase_cache:
                phrase_cache[phrase] = search_catalog_ilike(catalog, phrase)
            groups.append({"phrase": phrase, "candidates": phrase_cache[phrase]})
        jobs.append({"line_index": index, "raw": raw, "phrases": groups})
        logger.info(
            "map line=%s raw=%r phrases=%s",
            index,
            raw,
            [(group["phrase"], len(group["candidates"])) for group in groups],
        )

    try:
        mapped_ids = judge(jobs)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Ingredient judge failed: {exc}",
        ) from exc
    while len(mapped_ids) < len(jobs):
        mapped_ids.append(None)

    unit_jobs: list[dict[str, Any]] = []
    resolved_ingredients: list[CatalogIngredient | None] = []
    failed: list[str] = []

    for job, mapped_id in zip(jobs, mapped_ids):
        raw = str(job["raw"])
        allowed = _allowed_ids(job)
        ingredient = allowed.get(int(mapped_id)) if mapped_id is not None else None
        resolved_ingredients.append(ingredient)
        if ingredient is None:
            logger.info("map line=%s raw=%r food=unmapped", job["line_index"], raw)
            failed.append(raw)
            continue
        logger.info(
            "map line=%s raw=%r food=%s",
            job["line_index"],
            raw,
            _food_label(ingredient),
        )
        unit_jobs.append(
            {
                "line_index": job["line_index"],
                "raw": raw,
                "ingredient": ingredient,
                "quantity": 1.0,
                "total_grams": None,
            }
        )

    sequence_by_line: dict[int, Optional[int]] = {}
    unit_job_by_line: dict[int, dict[str, Any]] = {}
    if unit_jobs:
        try:
            sequences = unit_picker(unit_jobs)
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Ingredient unit failed: {exc}",
            ) from exc
        while len(sequences) < len(unit_jobs):
            sequences.append(None)
        sequence_by_line = {
            job["line_index"]: seq for job, seq in zip(unit_jobs, sequences)
        }
        unit_job_by_line = {job["line_index"]: job for job in unit_jobs}

    ner_out: list[str] = []
    pending: list[dict[str, Any]] = []

    for job, ingredient in zip(jobs, resolved_ingredients):
        raw = str(job["raw"])
        if ingredient is None:
            continue
        unit_job = unit_job_by_line.get(job["line_index"], {})
        quantity = float(unit_job.get("quantity") or 1.0)
        sequence_number = sequence_by_line.get(job["line_index"])
        total_grams = unit_job.get("total_grams")
        portion = None
        grams_path = "unit_llm"
        # Portion path wins whenever a sequence was chosen.
        if sequence_number is not None and sequence_number >= 0:
            total_grams = None
            portion = find_portion_by_sequence(ingredient.portions, sequence_number)
            grams_path = "unit_llm" if portion is not None else "unresolved"
        elif total_grams is not None:
            grams_path = "unit_llm_grams"
        else:
            grams_path = "unresolved"
        resolved = grams_from_portion(
            portion, quantity=quantity, total_grams=total_grams
        )
        if resolved is None:
            logger.info(
                "map line=%s raw=%r food=%s grams_path=%s grams=unresolved",
                job["line_index"],
                raw,
                _food_label(ingredient),
                grams_path,
            )
            failed.append(raw)
            continue
        grams, quantity, stored_unit = resolved
        category = category_for_mapped_id(ingredient.id)
        logger.info(
            "map line=%s raw=%r food=%s grams_path=%s qty=%s unit=%r grams=%s",
            job["line_index"],
            raw,
            _food_label(ingredient),
            grams_path,
            quantity,
            stored_unit,
            grams,
        )
        ner_out.append(_chosen_phrase(job, ingredient.id) or ingredient.natural_name)
        pending.append(
            {
                "mapped_id": ingredient.id,
                "mapped_name": ingredient.name,
                "quantity": round(quantity, 4),
                "unit": stored_unit,
                "total_grams": grams,
                "category": category,
            }
        )

    if failed and require_all:
        preview = "; ".join(failed[:5])
        extra = f" (+{len(failed) - 5} more)" if len(failed) > 5 else ""
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Could not map these ingredient lines to the catalog. "
                f"Rephrase in English: {preview}{extra}"
            ),
        )

    mapped, servings = apply_adaptive_clamps(pending, estimated_servings)
    for item in mapped:
        logger.info(
            "map result id=%s name=%r qty=%s unit=%r total_grams=%s grams_per_serving=%s",
            item.get("mapped_id"),
            item.get("mapped_name"),
            item.get("quantity"),
            item.get("unit"),
            item.get("total_grams"),
            item.get("grams_per_serving"),
        )
    return cleaned, ner_out, mapped, servings


def scale_nutrition(nutrition_per_100g: dict | None, grams: float) -> dict[str, float]:
    multiplier = float(grams) / 100.0
    result: dict[str, float] = {}
    for key, raw in (nutrition_per_100g or {}).items():
        try:
            result[str(key)] = round(float(raw) * multiplier, 2)
        except (TypeError, ValueError):
            continue
    return result


def build_recipe_nutrition(
    mapped: list[dict[str, Any]],
    *,
    servings: Optional[int],
    catalog: CatalogIndex,
    display_ingredients: Optional[list[str]] = None,
) -> dict[str, Any] | None:
    if not mapped:
        return None
    portion_servings = servings if servings and servings > 0 else 1
    lines: list[dict[str, Any]] = []
    totals: dict[str, float] = {}
    for index, item in enumerate(mapped):
        try:
            mapped_id = int(item.get("mapped_id"))
        except (TypeError, ValueError):
            continue
        ingredient = catalog.by_id.get(mapped_id)
        if ingredient is None:
            continue
        grams = float(item.get("total_grams") or 0)
        scaled = scale_nutrition(ingredient.nutrition, grams)
        display = (
            display_ingredients[index]
            if display_ingredients and index < len(display_ingredients)
            else ingredient.natural_name or ingredient.name
        )
        lines.append(
            {
                "display_string": display,
                "grams": round(grams, 2),
                "nutrition": scaled,
            }
        )
        for key, value in scaled.items():
            totals[key] = round(totals.get(key, 0.0) + value, 2)
    if not lines:
        return None
    per_serving = {
        key: round(value / portion_servings, 2) for key, value in totals.items()
    }
    return {"per_serving": per_serving, "total": totals, "ingredients": lines}
