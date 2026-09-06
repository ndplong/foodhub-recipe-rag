"""Aisle labels from USDA foodCategory, stored on each mapped ingredient."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from config import DATA_ROOT

DEFAULT_AISLE = "Other"

_SLUG_NOISE = re.compile(r"[^a-z0-9]+")
_FDC_ID_RE = re.compile(r'"fdcId"\s*:\s*(\d+)')
_FOOD_CATEGORY_RE = re.compile(
    r'"foodCategory"\s*:\s*\{[^{}]*?"description"\s*:\s*"((?:\\.|[^"\\])*)"'
)


def recipe_data_root() -> Path:
    return Path(DATA_ROOT)


def coerce_aisle(value: Any) -> str:
    raw = str(value or "").strip()
    return raw or DEFAULT_AISLE


def aisle_slug(aisle: str) -> str:
    slug = _SLUG_NOISE.sub("-", coerce_aisle(aisle).casefold()).strip("-")
    return slug or "other"


def _parse_fdc_cache(raw: Any) -> dict[int, str]:
    lookup: dict[int, str] = {}
    if not isinstance(raw, dict):
        return lookup
    for key, value in raw.items():
        try:
            fdc_id = int(key)
        except (TypeError, ValueError):
            continue
        text = str(value or "").strip()
        if text:
            lookup[fdc_id] = text
    return lookup


def _load_fdc_aisle_file(path: Path) -> dict[int, str]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return _parse_fdc_cache(json.load(handle))


def _parse_usda_json(path: Path) -> dict[int, str]:
    lookup: dict[int, str] = {}
    if not path.is_file():
        return lookup
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            start = line.find("{")
            if start < 0 or '"fdcId"' not in line:
                continue
            fdc_id = None
            category = None
            try:
                obj, _ = decoder.raw_decode(line, start)
            except json.JSONDecodeError:
                obj = None
            if isinstance(obj, dict) and "fdcId" in obj:
                try:
                    fdc_id = int(obj["fdcId"])
                except (TypeError, ValueError):
                    fdc_id = None
                cat = obj.get("foodCategory")
                if isinstance(cat, dict):
                    category = str(cat.get("description") or "").strip()
                elif cat:
                    category = str(cat).strip()
            else:
                id_match = _FDC_ID_RE.search(line)
                cat_match = _FOOD_CATEGORY_RE.search(line)
                if id_match:
                    fdc_id = int(id_match.group(1))
                if cat_match:
                    category = cat_match.group(1)
            if fdc_id is not None and category:
                lookup[fdc_id] = category
    return lookup


@lru_cache(maxsize=1)
def load_fdc_aisles() -> dict[int, str]:
    """fdcId -> USDA foodCategory.description (cache file, else usda.json)."""
    root = recipe_data_root()
    cache_path = root / "fdc_aisle.json"
    lookup = _load_fdc_aisle_file(cache_path)
    if lookup:
        return lookup
    lookup = _parse_usda_json(root / "usda.json")
    if lookup:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as handle:
            json.dump({str(k): v for k, v in lookup.items()}, handle, ensure_ascii=False)
    return lookup


def aisle_for_mapped_id(mapped_id: Any) -> str:
    if mapped_id is None:
        return DEFAULT_AISLE
    try:
        fdc_id = int(mapped_id)
    except (TypeError, ValueError):
        return DEFAULT_AISLE
    return coerce_aisle(load_fdc_aisles().get(fdc_id))


def aisles_for_lines(lines: list[str], mapped: list | None) -> list[str]:
    """One aisle per ingredient line, taken from mapped_ingredients[i].aisle."""
    items = [item for item in (mapped or []) if isinstance(item, dict)]
    out: list[str] = []
    for index, _line in enumerate(lines):
        aisle = ""
        mapped_id = None
        if index < len(items):
            aisle = str(items[index].get("aisle") or "").strip()
            mapped_id = items[index].get("mapped_id")
        if not aisle:
            aisle = aisle_for_mapped_id(mapped_id)
        out.append(aisle)
    return out
