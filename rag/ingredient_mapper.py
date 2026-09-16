"""Map free-text English ingredient lines to USDA catalog + grams.

Matches foodhub_textrag dataProcessing (git 5ca90a0): lookup by aligned NER
keys, unit_cache.json densities, then adaptive serving clamps.

recipe_data caches used at map time:
  manual_overrides.json  — hand aliases → USDA id (wins)
  ner_to_id_cache.json   — TextRAG ID_MAP_FILE
  unit_cache.json        — TextRAG REGISTRY_FILE (cup/piece/category)

spaCy and the LLM density prompt are not used.
Cache misses fall back to local Qdrant hybrid search on the ingredients collection.
portion_cache.json is not used.
"""

from __future__ import annotations

import csv
import fractions
import itertools
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional, Protocol

from fastapi import HTTPException, status

from config import DATA_ROOT, INGREDIENTS_CSV
from rag.aisle import aisle_for_mapped_id
from rag.ingredient_qdrant import (
    lookup_ingredient_id,
    lookup_ingredient_ids,
)
from rag.ingredient_tokens import name_covers_query
from rag.ingredient_units import (
    CATEGORY_DEFAULTS,
    CATEGORY_MAX_PER_SERVING,
    DEFAULT_PROPS,
    LIQUID_CATEGORIES,
    MAX_ESTIMATED_SERVINGS,
    SOLID_GRAMS_PER_SERVING,
)

STANDARD_ABSOLUTE_WEIGHTS = {
    "dash": 0.6,
    "pinch": 0.3,
    "smidgen": 0.1,
    "drop": 0.05,
    "stick": 113.4,
}

# dataProcessing/nlp_utils.py UNIT_NORMALIZATION (5ca90a0)
UNIT_NORMALIZATION = {
    r"\b(c|c\.|cups?)\b": "cup",
    r"\b(tbsp|tbsp\.|tbs|tablespoons?)\b": "tablespoon",
    r"\b(tsp|tsp\.|teaspoons?)\b": "teaspoon",
    r"\b(qt|qt\.|quarts?)\b": "quart",
    r"\b(pt|pt\.|pints?)\b": "pint",
    r"\b(gal|gal\.|gallons?)\b": "gallon",
    r"\b(oz|oz\.|ounce|ounces)\b": "ounce",
    r"\b(lb|lb\.|pound|pounds)\b": "pound",
    r"\b(g|g\.|gram|grams)\b": "gram",
    r"\b(kg|kg\.|kilogram|kilograms|kilo|kilos)\b": "kilogram",
    r"\b(ml|milliliter|milliliters|millilitres)\b": "milliliter",
    r"\b(l|liter|liters|litres)\b": "liter",
    r"\b(fl\s?oz|fluid\sounces?)\b": "fluid_ounce",
    r"\b(cloves?)\b": "clove",
    r"\b(slices?)\b": "slice",
    r"\b(cans?|tins?)\b": "can",
    r"\b(bottles?)\b": "bottle",
    r"\b(head|heads)\b": "piece",
    r"\b(bunch|bunches)\b": "piece",
    r"\b(sprigs?|stalks?|ribs?|sheets?|squares?|pcs?|pieces?)\b": "piece",
    r"\b(pkg|pkg\.|packages?|packaged|packets?|pkts?|bags?|sacks?|envelopes?)\b": "package",
    r"\b(box|boxes|cartons?)\b": "box",
    r"\b(containers?|jars?|tubs?)\b": "container",
    r"\b(pinch|pinches)\b": "pinch",
    r"\b(dash|dashes)\b": "dash",
    r"\b(drop|drops)\b": "drop",
    r"\b(stick|sticks)\b": "stick",
    r"\b(smidgen|smidgens)\b": "smidgen",
}

VOLUME_MULTIPLIERS = {
    "cup": 1.0,
    "tablespoon": 0.0625,
    "teaspoon": 0.02083,
    "quart": 4.0,
    "pint": 2.0,
    "fluid_ounce": 0.125,
    "liter": 4.22675,
    "gallon": 16.0,
    "milliliter": 0.00422675,
}

# dataProcessing/nlp_utils.py NOISE_WORDS (5ca90a0)
NOISE_WORDS = [
    r"of", r"and", r"with", r"your", r"favorite", r"very", r"plus", r"amount", r"about",
    r"big", r"small", r"large", r"medium", r"extra", r"additional", r"approx",
    r"approximately", r"thick", r"thin", r"organic", r"natural", r"pure",
    r"homemade", r"store-bought", r"store bought", r"original", r"commercial", r"regular",
    r"handfuls?", r"generous", r"plenty", r"couple", r"dash(es)?", r"pinch(es)?",
    r"splashes", r"dollop",
    r"oz", r"ounce(s)?", r"pkg", r"package(s)?", r"c", r"cup(s)?", r"qt", r"quart(s)?",
    r"pt", r"pint(s)?", r"lb", r"pound(s)?", r"tbsp", r"tsp", r"teaspoon(s)?",
    r"tablespoon(s)?", r"g", r"gram(s)?", r"ml", r"liter(s)?", r"head(s)?",
    r"bunch(es)?", r"can(s)?", r"tin(s)?", r"box(es)?", r"container(s)?",
    r"jar(s)?", r"bottle(s)?",
    r"chopped", r"minced", r"diced", r"sliced", r"shredded", r"crushed", r"ground",
    r"grated", r"peeled", r"seeded", r"cored", r"softened", r"melted", r"cooked",
    r"uncooked", r"raw", r"fresh(ly)?", r"dried", r"snipped", r"blanched", r"toasted",
    r"roasted", r"scrubbed", r"fine", r"charred", r"jarred",
    r"finely", r"thinly", r"roughly", r"coarsely", r"lightly", r"tightly packed",
    r"optional", r"divided", r"to taste", r"for garnish(ing)?", r"for serving",
    r"for frying", r"at room temperature", r"recipe follows", r"nife", r"knife",
    r"bring to a boil", r"remove from heat", r"set aside", r"pkgs",
    r"fully incorporate", r"deep golden brown", r"until", r"understanding",
    r"remain", r"degree f", r"slowly", r"into piece",
    r"calories", r"carbs", r"carbohydrates", r"protein", r"sodium", r"fat",
    r"cholesterol", r"dietary fiber", r"mg",
]

NOISE_PATTERN = re.compile(r"\b(" + "|".join(NOISE_WORDS) + r")\b", flags=re.IGNORECASE)

TOOL_KEYWORDS = ["mixer", "bowl", "pan", "scraper", "oven", "attachment", "skillet", "foil"]
_TOOL_NER_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(word) for word in TOOL_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)

_GARBAGE_NER = {"a", "an", "the", "hi", "no", "yes", "and", "or", "with", "for", "some", "few", "any", "favorite"}


class IngredientLike(Protocol):
    id: int
    name: str
    natural_name: str
    unit_conversions: dict


_CSV_META_COLUMNS = {
    "id",
    "name",
    "natural name",
    "dietary_tags",
    "portions",
    "aisle",
}


@dataclass
class CatalogIngredient:
    id: int
    name: str
    natural_name: str
    unit_conversions: dict = field(default_factory=dict)
    nutrition: dict[str, float] = field(default_factory=dict)
    aisle: str = ""


@dataclass
class CatalogIndex:
    by_id: dict[int, CatalogIngredient]
    by_lower: dict[str, list[CatalogIngredient]]
    rows: list[CatalogIngredient]


def recipe_data_root() -> Path:
    return Path(DATA_ROOT)


def _parse_id_map(raw: Any) -> dict[str, int]:
    result: dict[str, int] = {}
    if not isinstance(raw, dict):
        return result
    for key, value in raw.items():
        if value is None or value is False:
            continue
        try:
            result[str(key).lower().strip()] = int(value)
        except (TypeError, ValueError):
            continue
    return result


def _load_json(name: str) -> Any:
    path = recipe_data_root() / name
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def load_unit_cache() -> dict:
    """NER/id → cup/piece/category densities. TextRAG REGISTRY_FILE (unit_cache.json)."""
    raw = _load_json("unit_cache.json")
    return raw if isinstance(raw, dict) else {}


@lru_cache(maxsize=1)
def load_id_map() -> dict[str, int]:
    """Alias → USDA id. Overrides win, then ner_to_id_cache (TextRAG ID_MAP_FILE)."""
    cache = _parse_id_map(_load_json("ner_to_id_cache.json"))
    cache.update(_parse_id_map(_load_json("manual_overrides.json")))
    return cache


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
    by_lower: dict[str, list[CatalogIngredient]] = {}
    rows: list[CatalogIngredient] = []
    if not path.is_file():
        return CatalogIndex(by_id=by_id, by_lower=by_lower, rows=rows)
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
            aisle = str(row.get("aisle") or "").strip() or aisle_for_mapped_id(fdc_id)
            item = CatalogIngredient(
                id=fdc_id,
                name=name,
                natural_name=natural,
                nutrition=_nutrition_from_row(row),
                aisle=aisle,
            )
            by_id[fdc_id] = item
            rows.append(item)
            for label in (natural.lower(), name.lower()):
                by_lower.setdefault(label, []).append(item)
    return CatalogIndex(by_id=by_id, by_lower=by_lower, rows=rows)


def normalize_unit(text: str) -> str | None:
    lowered = str(text).lower()
    for pattern, unit in UNIT_NORMALIZATION.items():
        if re.search(pattern, lowered):
            return unit
    return None


def parse_qty_local(qty_str: str | None) -> float | None:
    if not qty_str:
        return None
    s = str(qty_str).lower().strip()
    match = re.search(r"(?<![a-z])(\d+\s+\d+/\d+|\d+/\d+|\d*\.\d+|\d+)", s)
    if match:
        try:
            return float(
                sum(
                    fractions.Fraction(part)
                    for part in match.group(1).replace("-", " ").split()
                )
            )
        except (ValueError, ZeroDivisionError):
            pass
    word_map = {"a": 1, "an": 1, "half": 0.5, "quarter": 0.25, "couple": 2}
    for word, value in word_map.items():
        if re.search(rf"\b{word}\b", s):
            return value
    return None


def get_weight_deterministic(raw: str) -> float | None:
    match = re.search(
        r"([\d\s\./-]+)\s*(oz|oz\.|ounce|ounces|lb|lb\.|pound|pounds|g|gram|grams|kg)",
        str(raw).lower(),
    )
    if not match:
        return None
    qty = parse_qty_local(match.group(1))
    if qty is None:
        return None
    unit = match.group(2).replace(".", "").rstrip("s")
    unit_map = {
        "oz": 28.35,
        "ounce": 28.35,
        "lb": 453.59,
        "pound": 453.59,
        "kg": 1000,
        "g": 1,
        "gram": 1,
    }
    return qty * unit_map.get(unit, 1)


class ParsedIngredient:
    def __init__(self, raw_text: str):
        self.raw = str(raw_text)
        self.lower = self.raw.lower()
        clean = re.sub(r"http\S+", "", self.lower)
        clean = re.sub(r"www\.\S+", "", clean)
        self.clean_lower = clean
        self.grams_explicit = get_weight_deterministic(self.clean_lower)
        self.qty = parse_qty_local(self.clean_lower)
        self.unit = normalize_unit(self.clean_lower)
        self.is_cooked = any(
            w in self.lower
            for w in ["cooked", "boiled", "steamed", "leftover", "roasted", "baked"]
        )
        self.is_dry_raw = any(
            w in self.lower for w in ["dry", "raw", "uncooked", "fresh"]
        )


def clean_search_text(raw: str) -> str:
    """NER fallback from a raw line. dataProcessing/parsing.py without spaCy lemma."""
    clean_search = str(raw).lower()
    clean_search = re.sub(r"http\S+", "", clean_search)
    clean_search = re.sub(r"www\.\S+", "", clean_search)
    clean_search = re.sub(r"\bnone\b", " ", clean_search)
    clean_search = re.sub(r"\([^)]*\)", " ", clean_search)
    clean_search = re.sub(r"^[a-z ]+?: *", "", clean_search)
    clean_search = re.sub(r"\b\d*\s*ounces?,?\s*(weight|fluid)\b", " ", clean_search)
    clean_search = clean_search.split(",")[0]
    clean_search = re.split(r"\bor\b", clean_search)[0]
    clean_search = re.split(r"\bif\b", clean_search)[0]
    clean_search = re.split(r"\bfor\b", clean_search)[0]
    clean_search = re.sub(r"[\d\./-]+", " ", clean_search)
    clean_search = re.sub(r"\bx\b", " ", clean_search)
    clean_search = clean_search.replace("msg", "monosodium glutamate")
    clean_search = NOISE_PATTERN.sub("", clean_search)
    clean_search = re.sub(r"[-\s]+", " ", clean_search).strip()
    clean_search = clean_search.strip(" (:,;-")
    return clean_search if clean_search.strip() else ""


def _is_garbage_ner(ner_str: str, raw_str: str) -> bool:
    if not ner_str or len(ner_str) <= 2:
        return True
    if len(ner_str.split()) > 6:
        return True
    if ner_str in _GARBAGE_NER:
        return True
    if any(char.isdigit() for char in ner_str):
        return True
    if any(char in ner_str for char in ["$", "=", "+", "@", "#", "(", ")", '"']):
        return True
    if _TOOL_NER_PATTERN.search(ner_str):
        return True
    if not any(word in raw_str for word in ner_str.split()):
        return True
    if ner_str.endswith(":"):
        return True
    return False


_TRAILING_CUT_WORDS = {
    "fillet",
    "fillets",
    "cube",
    "cubes",
    "slice",
    "slices",
    "strip",
    "strips",
    "chunk",
    "chunks",
    "ring",
    "rings",
    "wedge",
    "wedges",
    "cutlet",
    "cutlets",
    "steak",
    "steaks",
}


def cache_aligned_key(key: str) -> str:
    """Map a raw/NER phrase onto a cache key by dropping modifiers, not the food.

    `kaffir lime leaves` → `lime leaves`, `white fish fillets` → `white fish`.
    Do not turn `chicken wing` into `chicken`.
    """
    id_map = load_id_map()
    key = str(key or "").lower().strip()
    if not key:
        return key
    if key in id_map:
        return key
    tokens = [token for token in re.split(r"[^a-z0-9]+", key) if token]
    if not tokens:
        return key

    trimmed = list(tokens)
    while len(trimmed) > 1 and trimmed[-1] in _TRAILING_CUT_WORDS:
        trimmed.pop()
        candidate = " ".join(trimmed)
        if candidate in id_map:
            return candidate

    for start in range(len(trimmed)):
        candidate = " ".join(trimmed[start:])
        if candidate in id_map:
            return candidate
    return key


def align_ingredients(raws: list[str], ners: list[str] | None) -> list[tuple[str, str]]:
    """Pair each raw line with a NER lookup key (dataProcessing/parsing.py)."""
    pairs: list[tuple[str, str]] = []
    for raw, ner in itertools.zip_longest(raws, ners or [], fillvalue=""):
        raw_str = str(raw).lower()
        ner_str = str(ner).strip().lower()
        if _is_garbage_ner(ner_str, raw_str):
            ner_str = clean_search_text(raw)
        ner_str = cache_aligned_key(ner_str)
        pairs.append((str(raw), ner_str))
    return pairs


def resolve_textrag_props(clean_key: str, ing_id: Any, registry: dict) -> dict:
    """Density merge from dataProcessing/utils.resolve_props (5ca90a0).

    Category is intentionally dropped after merging CATEGORY_DEFAULTS, so
    assemble_recipe treated almost every line as produce_medium for servings
    and CATEGORY_MAX_PER_SERVING clamps. Cup/piece weights still use the
    real culinary category defaults.
    """
    props = registry.get(clean_key) or registry.get(str(ing_id))
    if not props:
        return dict(DEFAULT_PROPS)

    category = props.get("category")
    if category in CATEGORY_DEFAULTS:
        merged = CATEGORY_DEFAULTS[category].copy()
        merged.update({k: v for k, v in props.items() if k != "category"})
        return merged
    return dict(props)


def compute_grams(parsed: ParsedIngredient, props: dict) -> float:
    if parsed.grams_explicit is not None:
        return float(parsed.grams_explicit)
    if parsed.qty is None:
        return float(props.get("unquantified") or DEFAULT_PROPS["unquantified"])
    unit = parsed.unit
    if unit in STANDARD_ABSOLUTE_WEIGHTS:
        return parsed.qty * STANDARD_ABSOLUTE_WEIGHTS[unit]
    if unit in VOLUME_MULTIPLIERS:
        cup = float(props.get("cup") or DEFAULT_PROPS["cup"])
        return parsed.qty * VOLUME_MULTIPLIERS[unit] * cup
    if unit and unit in props:
        try:
            return parsed.qty * float(props[unit])
        except (TypeError, ValueError):
            pass
    piece = float(props.get("piece") or DEFAULT_PROPS["piece"])
    return parsed.qty * max(piece, 10.0)


def apply_state_correction(
    parsed: ParsedIngredient, mapped_db_name: str, grams: float, category: str
) -> float:
    db_lower = str(mapped_db_name).lower()
    is_db_dry = any(word in db_lower for word in ["dry", "raw", "uncooked"])
    if parsed.is_cooked and is_db_dry:
        if category == "grain":
            if "rice" in parsed.lower:
                return grams * 0.33
            if "oat" in parsed.lower:
                return grams * 0.20
            return grams * 0.40
        if "bean" in parsed.lower or "lentil" in parsed.lower:
            return grams * 0.35
    is_db_cooked = "cooked" in db_lower or "roasted" in db_lower
    if category == "meat" and parsed.is_dry_raw and is_db_cooked:
        return grams * 0.75
    return grams


def apply_adaptive_clamps(
    items: list[dict[str, Any]],
    estimated_servings: Optional[int] = None,
) -> tuple[list[dict[str, Any]], int]:
    """Servings + per-category gram caps from dataProcessing/utils.py."""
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
        aisle = str(item.get("aisle") or "").strip() or aisle_for_mapped_id(
            item.get("mapped_id")
        )
        mapped.append(
            {
                "mapped_id": item["mapped_id"],
                "mapped_name": item["mapped_name"],
                "total_grams": round(grams, 2),
                "grams_per_serving": round(grams / servings, 2),
                "aisle": aisle,
            }
        )
    return mapped, servings


def _lookup_by_id(mapped_id: int, catalog: CatalogIndex):
    return catalog.by_id.get(mapped_id)


def props_for_ingredient(search_key: str, ingredient: IngredientLike) -> dict:
    """Grams table: unit_cache.json (by NER key or USDA id), else catalog conversions."""
    registry = load_unit_cache()
    key = search_key.lower().strip()
    if key in registry or str(ingredient.id) in registry:
        return resolve_textrag_props(key, ingredient.id, registry)
    conversions = ingredient.unit_conversions or {}
    if conversions:
        return resolve_textrag_props(key, ingredient.id, {str(ingredient.id): conversions})
    return dict(DEFAULT_PROPS)


def _normalize_match_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", str(text).lower())
    out: list[str] = []
    for token in tokens:
        if token in {"and", "or", "the", "a", "an", "with"}:
            continue
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        out.append(token)
    return out


def _fuzzy_rank(ingredient: IngredientLike, key: str) -> tuple[int, int, int]:
    query = _normalize_match_tokens(key)
    query_set = set(query)
    name = _normalize_match_tokens(ingredient.natural_name or "")
    extra = len(set(name) - query_set)
    missing = len(query_set - set(name))
    length_gap = abs(len(ingredient.natural_name or "") - len(key))
    return (missing, extra, length_gap)


def _ingredient_tokens(ingredient: IngredientLike) -> set[str]:
    return set(_normalize_match_tokens(ingredient.natural_name)) | set(
        _normalize_match_tokens(ingredient.name)
    )


def _exact_from_catalog(catalog: CatalogIndex, key: str) -> CatalogIngredient | None:
    hits = catalog.by_lower.get(key) or []
    if not hits:
        return None
    return min(hits, key=lambda row: len(row.natural_name or ""))


def _fuzzy_from_catalog(catalog: CatalogIndex, key: str) -> CatalogIngredient | None:
    tokens = _normalize_match_tokens(key)
    if not tokens:
        return None
    candidates = [
        row
        for row in catalog.rows
        if all(token in _ingredient_tokens(row) for token in tokens)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: _fuzzy_rank(row, key))


def match_ingredient(
    search_key: str,
    catalog: CatalogIndex,
) -> IngredientLike | None:
    key = search_key.lower().strip()
    if not key:
        return None

    cached_id = load_id_map().get(key)
    if cached_id:
        row = _lookup_by_id(cached_id, catalog)
        if row is not None:
            return row

    qdrant_id = lookup_ingredient_id(key)
    if qdrant_id:
        row = _lookup_by_id(qdrant_id, catalog)
        if row is not None and name_covers_query(
            key, row.name, row.natural_name or ""
        ):
            return row

    exact = _exact_from_catalog(catalog, key)
    if exact is not None:
        return exact
    return _fuzzy_from_catalog(catalog, key)


def map_ingredient_lines(
    lines: list[str],
    estimated_servings: Optional[int] = None,
    ner: Optional[list[str]] = None,
    catalog: Optional[CatalogIndex] = None,
    require_all: bool = True,
) -> tuple[list[str], list[str], list[dict[str, Any]], int]:
    cleaned = [str(line).strip() for line in lines if str(line).strip()]
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one ingredient line is required",
        )

    if catalog is None:
        catalog = load_catalog_index()

    aligned = align_ingredients(cleaned, ner)
    missing = [
        key
        for _raw, key in aligned
        if key and key not in load_id_map()
    ]
    if missing:
        lookup_ingredient_ids(missing)

    failed: list[str] = []
    ner_out: list[str] = []
    pending: list[dict[str, Any]] = []

    for raw, search_key in aligned:
        parsed = ParsedIngredient(raw)
        ingredient = match_ingredient(search_key, catalog)
        if ingredient is None:
            failed.append(raw)
            continue

        props = props_for_ingredient(search_key, ingredient)
        grams = compute_grams(parsed, props)
        # TextRAG assemble_recipe: category after resolve_props drop → produce_medium.
        category = str(props.get("category") or "produce_medium")
        grams = apply_state_correction(parsed, ingredient.name, grams, category)
        ner_out.append(search_key)
        pending.append(
            {
                "mapped_id": ingredient.id,
                "mapped_name": ingredient.name,
                "total_grams": grams,
                "category": category,
                "aisle": str(getattr(ingredient, "aisle", "") or "").strip()
                or aisle_for_mapped_id(ingredient.id),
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
    return cleaned, ner_out, mapped, servings


def ensure_mapped_aisles(
    mapped: list[dict[str, Any]],
    catalog: Optional[CatalogIndex] = None,
) -> list[dict[str, Any]]:
    """Fill missing aisle from the ingredients catalog, then USDA lookup."""
    if catalog is None:
        catalog = load_catalog_index()
    filled: list[dict[str, Any]] = []
    for item in mapped:
        if not isinstance(item, dict):
            continue
        copy = dict(item)
        if not str(copy.get("aisle") or "").strip():
            mapped_id = copy.get("mapped_id")
            row = None
            try:
                row = catalog.by_id.get(int(mapped_id))
            except (TypeError, ValueError):
                row = None
            copy["aisle"] = (
                str(getattr(row, "aisle", "") or "").strip()
                or aisle_for_mapped_id(mapped_id)
            )
        filled.append(copy)
    return filled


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
