"""Map free-text English ingredient lines to USDA catalog + grams.

LLM reads ingredients plus cooking directions and returns, per line, a prepared
`ingredient` phrase and a base `ner` span. Search USDA with the ingredient
string (first catalog hit). If none, peel tokens from the front/back until the
remaining span is `ner`. A second LLM picks a USDA foodPortion. Explicit
g/oz/lb skip the unit LLM.
"""

from __future__ import annotations

import csv
import fractions
import json
import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from inspect import Parameter, signature
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException, status
from pydantic import BaseModel, Field

from config import DATA_ROOT, INGREDIENTS_CSV
from rag.aisle import aisle_for_mapped_id
from rag.ingredient_units import (
    CATEGORY_DEFAULTS,
    CATEGORY_MAX_PER_SERVING,
    DEFAULT_PROPS,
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

SEARCH_LIMIT = 1
_CSV_META_COLUMNS = {
    "id",
    "name",
    "natural name",
    "dietary_tags",
    "portions",
}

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


@dataclass
class CatalogIngredient:
    id: int
    name: str
    natural_name: str
    portions: list[dict[str, Any]] = field(default_factory=list)
    nutrition: dict[str, float] = field(default_factory=dict)


@dataclass
class CatalogIndex:
    by_id: dict[int, CatalogIngredient]
    rows: list[CatalogIngredient]


class PhraseSplitLine(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    ingredient: str = Field(
        description="Prepared food phrase as used in the dish, no quantity or unit."
    )
    ner: str = Field(
        description="Base commodity span inside ingredient, e.g. chicken drumstick."
    )


class PhraseSplitResult(BaseModel):
    lines: list[PhraseSplitLine]


class LineJudgePick(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    rationale: str = Field(
        default="",
        description="Short reasoning: which candidate is the same edible food and why.",
    )
    mapped_id: int = Field(
        default=-1,
        description="Chosen USDA id from that line's candidate lists, or -1 to reject all.",
    )


class LineJudgeResult(BaseModel):
    lines: list[LineJudgePick]


class LineUnitPick(BaseModel):
    line_index: int = Field(description="0-based index of the raw ingredient line.")
    rationale: str = Field(
        default="",
        description="Short reasoning: why this portion matches the written amount.",
    )
    sequence_number: int = Field(
        default=-1,
        description="foodPortions.sequenceNumber of the chosen portion, or -1 if none fit.",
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
    return CatalogIndex(by_id=by_id, rows=rows)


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
        r"([\d\s\./-]+?)\s*(ounces?|oz\.?|pounds?|lb\.?|grams?|kg|g)(?![a-z])",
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


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def _stems(token: str) -> set[str]:
    token = str(token or "").lower()
    out = {token}
    if token.endswith("s") and len(token) > 3:
        out.add(token[:-1])
    return out


def _query_tokens(query: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in _TOKEN_RE.findall(str(query or "").lower()):
        if not token or token in seen:
            continue
        seen.add(token)
        tokens.append(token)
    return tokens


def _token_hit(token: str, hay_tokens: set[str], hay_text: str) -> bool:
    stems = _stems(token)
    if any(_stems(item) & stems for item in hay_tokens):
        return True
    return token in hay_text


def _tokens_covered(needed: list[str], hay_tokens: set[str], hay_text: str) -> bool:
    if not needed:
        return False
    return all(_token_hit(token, hay_tokens, hay_text) for token in needed)


def _row_matches_query(query: str, row: CatalogIngredient) -> bool:
    q = str(query or "").lower().strip()
    if not q:
        return False
    natural = (row.natural_name or "").lower()
    name = (row.name or "").lower()
    if q in natural or q in name:
        return True
    hay_text = f"{natural} {name}"
    return _tokens_covered(_query_tokens(q), _tokens(hay_text), hay_text)


def search_catalog_ilike(
    catalog: CatalogIndex,
    query: str,
    limit: int = SEARCH_LIMIT,
) -> list[CatalogIngredient]:
    """First catalog rows whose name contains the query or all of its tokens."""
    q = str(query or "").lower().strip()
    if not q:
        return []
    hits: list[CatalogIngredient] = []
    for row in catalog.rows:
        if not _row_matches_query(q, row):
            continue
        hits.append(row)
        if len(hits) >= max(0, limit):
            break
    logger.info(
        "catalog search %r -> top%s: %s",
        q,
        limit,
        _food_labels(hits) or "(none)",
    )
    return hits


def normalize_phrase(raw: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(raw or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def normalize_phrases(phrases: list[str], fallback: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in phrases:
        phrase = re.sub(r"\s+", " ", str(raw or "").lower()).strip()
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        out.append(phrase)
    out.sort(key=len, reverse=True)
    if not out and fallback:
        out = [fallback]
    return out


def _ordered_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def _find_token_span(hay: list[str], needle: list[str]) -> int:
    if not needle:
        return -1
    width = len(needle)
    for index in range(len(hay) - width + 1):
        if hay[index : index + width] == needle:
            return index
    return -1


def peel_toward_ner(ingredient: str, ner: str) -> list[str]:
    """Search queries: full ingredient, then drop leading/trailing tokens down to ner."""
    prepared = normalize_phrase(ingredient)
    base = normalize_phrase(ner)
    out: list[str] = []
    seen: set[str] = set()

    def add(text: str) -> None:
        phrase = normalize_phrase(text)
        if phrase and phrase not in seen:
            seen.add(phrase)
            out.append(phrase)

    add(prepared)
    tokens = _ordered_tokens(prepared)
    ner_tokens = _ordered_tokens(base)
    if not tokens:
        add(base)
        return out

    current = list(tokens)
    span = _find_token_span(current, ner_tokens) if ner_tokens else 0
    if span > 0:
        while current and _find_token_span(current, ner_tokens) > 0:
            current = current[1:]
            add(" ".join(current))
    elif span < 0 and ner_tokens:
        while len(current) > 1:
            current = current[1:]
            add(" ".join(current))
        while len(current) > 1:
            current = current[:-1]
            add(" ".join(current))
        add(base)
        return out

    while ner_tokens and current != ner_tokens and len(current) > len(ner_tokens):
        current = current[:-1]
        add(" ".join(current))
    add(base)
    return out


def _as_ingredient_ner(item: Any, fallback: str = "") -> tuple[str, str]:
    fallback_phrase = normalize_phrase(fallback)
    if isinstance(item, dict):
        ingredient = normalize_phrase(item.get("ingredient") or "")
        ner = normalize_phrase(item.get("ner") or "")
        ingredient = ingredient or ner or fallback_phrase
        return ingredient, ner or ingredient
    if isinstance(item, (list, tuple)):
        phrases = [normalize_phrase(part) for part in item if normalize_phrase(str(part))]
        if not phrases:
            return fallback_phrase, fallback_phrase
        return phrases[0], phrases[-1]
    phrase = normalize_phrase(item)
    phrase = phrase or fallback_phrase
    return phrase, phrase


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


def find_portion(portions: list[dict[str, Any]], unit: str | None) -> dict[str, Any] | None:
    wanted = str(unit or "").strip().lower()
    if not wanted:
        return None
    aliases = {"grams": "g", "gram": "g", "tsps": "tsp", "tbsps": "tbsp", "cups": "cup"}
    wanted = aliases.get(wanted, wanted)
    for item in portions:
        label = portion_label(item).lower()
        if label == wanted or wanted in label.split(","):
            return item
    return None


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
    parsed: ParsedIngredient,
    portion: dict[str, Any] | None,
) -> tuple[float, float, str] | None:
    """Return (grams, quantity, unit). Explicit weights skip USDA portions."""
    if parsed.grams_explicit is not None:
        grams = float(parsed.grams_explicit)
        return grams, grams, "g"
    qty = parsed.qty if parsed.qty is not None else 1.0
    if portion is None:
        return None
    amount = float(portion.get("amount") or 1.0) or 1.0
    grams = qty * (portion_grams(portion) / amount)
    return grams, float(qty), portion_label(portion)


def _line_qty(parsed: ParsedIngredient) -> float:
    return float(parsed.qty) if parsed.qty is not None else 1.0


def _implied_grams(parsed: ParsedIngredient, portion: dict[str, Any]) -> float:
    amount = float(portion.get("amount") or 1.0) or 1.0
    return _line_qty(parsed) * (portion_grams(portion) / amount)


def _typical_piece_grams(parsed: ParsedIngredient, category: str | None = None) -> float:
    defaults = CATEGORY_DEFAULTS.get(str(category or ""), DEFAULT_PROPS)
    piece = defaults.get("piece", DEFAULT_PROPS["piece"])
    return float(piece) * _line_qty(parsed)


def _portion_name_overlap(parsed: ParsedIngredient, portion: dict[str, Any]) -> int:
    line_tokens = _tokens(clean_search_text(parsed.raw))
    return len(line_tokens & _tokens(portion_label(portion)))


def heuristic_pick_portion(
    parsed: ParsedIngredient,
    portions: list[dict[str, Any]],
    typical_grams: float | None = None,
) -> dict[str, Any] | None:
    if parsed.grams_explicit is not None or not portions:
        return None
    if parsed.unit:
        hit = find_portion(portions, parsed.unit)
        if hit is not None:
            return hit
    target = (
        float(typical_grams)
        if typical_grams is not None
        else _typical_piece_grams(parsed)
    )

    def sort_key(item: dict[str, Any]) -> tuple[int, float, int]:
        implied = _implied_grams(parsed, item)
        seq = int(item.get("sequence_number") or 0)
        return (-_portion_name_overlap(parsed, item), abs(implied - target), seq)

    return min(portions, key=sort_key)


def _format_portion(item: dict[str, Any], *, qty: float) -> str:
    amount = float(item.get("amount") or 1.0) or 1.0
    gram_weight = portion_grams(item)
    implied = qty * (gram_weight / amount)
    return (
        f"sequence_number={item.get('sequence_number')} "
        f"amount={item.get('amount')} "
        f"gram_weight={gram_weight} "
        f"modifier={portion_label(item)!r} "
        f"implied_grams={round(implied, 1)}"
    )


def _food_label(row: CatalogIngredient) -> str:
    return f"{row.id} {row.natural_name or row.name}"


def _food_labels(rows: list[CatalogIngredient]) -> str:
    return "; ".join(_food_label(row) for row in rows)


def _format_candidate(row: CatalogIngredient) -> str:
    return f"    id={row.id} natural_name={row.natural_name!r} name={row.name!r}"


def format_judge_prompt_body(jobs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for job in jobs:
        lines = [f"LINE {job['line_index']}: {job['raw']!r}"]
        for group in job["phrases"]:
            phrase = group["phrase"]
            candidates: list[CatalogIngredient] = group["candidates"]
            if not candidates:
                lines.append(f"  phrase {phrase!r}: no matches (skip)")
                continue
            lines.append(f"  phrase {phrase!r}:")
            lines.extend(_format_candidate(row) for row in candidates)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def format_unit_prompt_body(jobs: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for job in jobs:
        ingredient: CatalogIngredient = job["ingredient"]
        parsed = ParsedIngredient(str(job["raw"]))
        qty = _line_qty(parsed)
        unit_note = parsed.unit or "none"
        if parsed.grams_explicit is not None:
            weight_note = f"explicit_grams={parsed.grams_explicit}"
        else:
            weight_note = "no explicit weight (count or volume)"
        lines = [
            f"LINE {job['line_index']}: {job['raw']!r}",
            f"  parsed: qty={qty} unit={unit_note} {weight_note}",
            f"  id={ingredient.id} name={ingredient.name!r}",
            "  portions (implied_grams = qty * gram_weight / amount for THIS line):",
        ]
        if ingredient.portions:
            lines.extend(
                f"    {_format_portion(item, qty=qty)}" for item in ingredient.portions
            )
        else:
            lines.append("    none")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def fallback_phrases(raw: str) -> list[str]:
    cleaned = clean_search_text(raw)
    return [cleaned] if cleaned else []


def fallback_ingredient_ner(raw: str) -> tuple[str, str]:
    cleaned = clean_search_text(raw)
    return (cleaned, cleaned) if cleaned else ("", "")


def _format_directions(directions: Any) -> str:
    if directions is None:
        return "(none)"
    if isinstance(directions, str):
        text = directions.strip()
        return text or "(none)"
    lines = [str(item).strip() for item in directions if str(item).strip()]
    if not lines:
        return "(none)"
    return "\n".join(f"{index + 1}. {line}" for index, line in enumerate(lines))


def _phrase_fits_line(phrases: list[str], raw: str) -> bool:
    line_tokens = set(_query_tokens(re.sub(r"\d+", " ", str(raw or ""))))
    phrase_tokens: set[str] = set()
    for phrase in phrases:
        phrase_tokens |= set(_query_tokens(phrase))
    return bool(line_tokens and phrase_tokens and (line_tokens & phrase_tokens))


def _ner_fits_line(ner: str, raw: str) -> bool:
    return _phrase_fits_line([ner], raw) if ner else False


def _assign_split_phrases(
    result: PhraseSplitResult, lines: list[str]
) -> list[tuple[str, str]]:
    n = len(lines)
    by_index: dict[int, tuple[str, str]] = {}
    leftover: list[tuple[str, str]] = []
    for item in result.lines:
        pair = _as_ingredient_ner((item.ingredient, item.ner))
        idx = int(item.line_index)
        if 0 <= idx < n and idx not in by_index:
            by_index[idx] = pair
        else:
            leftover.append(pair)
    out: list[tuple[str, str]] = []
    leftover_i = 0
    for index in range(n):
        if index in by_index:
            out.append(by_index[index])
            continue
        if leftover_i < len(leftover):
            out.append(leftover[leftover_i])
            leftover_i += 1
            continue
        out.append(("", ""))
    return out


def _call_splitter(
    splitter: Callable[..., Any],
    lines: list[str],
    directions: Any,
) -> list[Any]:
    try:
        params = list(signature(splitter).parameters.values())
    except (TypeError, ValueError):
        return splitter(lines)
    names = {param.name for param in params}
    accepts_var = any(
        param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
        for param in params
    )
    if "directions" in names:
        return splitter(lines, directions=directions)
    positional = [
        param
        for param in params
        if param.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if accepts_var or len(positional) >= 2:
        return splitter(lines, directions)
    return splitter(lines)


def llm_split_phrases(
    lines: list[str],
    directions: Any = None,
) -> list[tuple[str, str]]:
    from rag.components.models import mapping_llm
    from rag.components.prompts import ingredient_phrase_split_prompt

    numbered = "\n".join(f"{index}: {line}" for index, line in enumerate(lines))
    chain = ingredient_phrase_split_prompt | mapping_llm.with_structured_output(
        PhraseSplitResult, method="json_schema", strict=True
    )
    result: PhraseSplitResult = chain.invoke(
        {
            "numbered_lines": numbered,
            "directions": _format_directions(directions),
        }
    )
    assigned = _assign_split_phrases(result, lines)
    out: list[tuple[str, str]] = []
    for index, raw in enumerate(lines):
        llm_ingredient, llm_ner = assigned[index] if index < len(assigned) else ("", "")
        fallback_ingredient, fallback_ner = fallback_ingredient_ner(raw)
        if llm_ner and not _ner_fits_line(llm_ner, raw):
            logger.info(
                "split line=%s raw=%r discarded_mismatched_llm ingredient=%r ner=%r",
                index,
                raw,
                llm_ingredient,
                llm_ner,
            )
            llm_ingredient, llm_ner = "", ""
        ingredient = llm_ingredient or fallback_ingredient
        ner = llm_ner or fallback_ner or ingredient
        source = "llm" if llm_ingredient or llm_ner else "fallback"
        logger.info(
            "split line=%s raw=%r ingredient=%r ner=%r fallback=%r source=%s",
            index,
            raw,
            ingredient,
            ner,
            fallback_ingredient,
            source,
        )
        out.append((ingredient, ner))
    return out


def heuristic_judge_lines(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    """Longest phrase with hits: first catalog candidate."""
    picks: list[Optional[int]] = []
    for job in jobs:
        chosen: CatalogIngredient | None = None
        for group in job["phrases"]:
            candidates: list[CatalogIngredient] = group["candidates"]
            if not candidates:
                continue
            chosen = candidates[0]
            break
        picks.append(None if chosen is None else chosen.id)
    return picks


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
                "judge node line=%s raw=%r phrase=%r n=%s pick=reject rationale=%r candidates=%s",
                job["line_index"],
                job["raw"],
                job["phrases"][0]["phrase"] if job["phrases"] else "",
                len(candidates),
                getattr(item, "rationale", "") if item is not None else "",
                _food_labels(candidates) or "(none)",
            )
            picks.append(None)
            continue
        allowed = _allowed_ids(job)
        mapped_id = int(item.mapped_id)
        chosen = allowed.get(mapped_id)
        if chosen is None:
            logger.info(
                "judge node line=%s raw=%r pick=%s not in node candidates rationale=%r candidates=%s",
                job["line_index"],
                job["raw"],
                mapped_id,
                item.rationale,
                _food_labels(candidates) or "(none)",
            )
            picks.append(None)
            continue
        logger.info(
            "judge node line=%s raw=%r phrase=%r n=%s pick=%s rationale=%r",
            job["line_index"],
            job["raw"],
            job["phrases"][0]["phrase"] if job["phrases"] else "",
            len(candidates),
            _food_label(chosen),
            item.rationale,
        )
        picks.append(mapped_id)
    return picks


def llm_pick_id(
    raw: str,
    phrase: str,
    candidates: list[CatalogIngredient],
    line_index: int,
    judge_batch: Callable[[list[dict[str, Any]]], list[Optional[int]]] | None = None,
) -> Optional[int]:
    """Pick one id from the candidate list. No multi-round tournament."""
    if not candidates:
        logger.info("judge line=%s phrase=%r empty candidates", line_index, phrase)
        return None
    if len(candidates) == 1:
        logger.info(
            "judge line=%s phrase=%r single candidate %s",
            line_index,
            phrase,
            _food_label(candidates[0]),
        )
        return candidates[0].id
    batch = judge_batch or _llm_judge_batch
    job = {
        "line_index": line_index,
        "raw": raw,
        "phrases": [{"phrase": phrase, "candidates": candidates}],
    }
    picks = batch([job])
    return picks[0] if picks else None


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
            chosen = llm_pick_id(raw, phrase, candidates, job["line_index"])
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


def heuristic_unit_lines(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    picks: list[Optional[int]] = []
    for job in jobs:
        parsed = ParsedIngredient(str(job["raw"]))
        ingredient: CatalogIngredient = job["ingredient"]
        typical = _typical_piece_grams(parsed, category_for_mapped_id(ingredient.id))
        portion = heuristic_pick_portion(
            parsed, ingredient.portions, typical_grams=typical
        )
        if portion is None:
            picks.append(None)
            continue
        try:
            picks.append(int(portion["sequence_number"]))
        except (TypeError, ValueError, KeyError):
            picks.append(None)
    return picks


def llm_unit_lines(jobs: list[dict[str, Any]]) -> list[Optional[int]]:
    if not jobs:
        return []
    from rag.components.models import mapping_llm
    from rag.components.prompts import ingredient_unit_judge_prompt

    chain = ingredient_unit_judge_prompt | mapping_llm.with_structured_output(
        LineUnitResult, method="json_schema", strict=True
    )
    result: LineUnitResult = chain.invoke(
        {"portion_body": format_unit_prompt_body(jobs)}
    )
    by_index = {item.line_index: item for item in result.lines}
    picks: list[Optional[int]] = []
    for job in jobs:
        ingredient: CatalogIngredient = job["ingredient"]
        item = by_index.get(job["line_index"])
        if item is None or item.sequence_number < 0:
            logger.info(
                "unit line=%s raw=%r food=%s pick=reject rationale=%r",
                job["line_index"],
                job["raw"],
                _food_label(ingredient),
                getattr(item, "rationale", "") if item is not None else "",
            )
            picks.append(None)
            continue
        portion = find_portion_by_sequence(ingredient.portions, item.sequence_number)
        logger.info(
            "unit line=%s raw=%r food=%s seq=%s portion=%r implied_grams=%s rationale=%r",
            job["line_index"],
            job["raw"],
            _food_label(ingredient),
            item.sequence_number,
            portion_label(portion) if portion else None,
            round(_implied_grams(ParsedIngredient(str(job["raw"])), portion), 1)
            if portion
            else None,
            item.rationale,
        )
        picks.append(item.sequence_number)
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
    split_fn: Optional[Callable[..., Any]] = None,
    judge_fn: Optional[Callable[[list[dict[str, Any]]], list[Optional[int]]]] = None,
    unit_fn: Optional[Callable[[list[dict[str, Any]]], list[Optional[int]]]] = None,
    directions: Any = None,
) -> tuple[list[str], list[str], list[dict[str, Any]], int]:
    del ner  # kept for callers; cascade uses the split LLM's ner span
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
    unit_picker = unit_fn or llm_unit_lines

    try:
        split_rows = _call_splitter(splitter, cleaned, directions)
    except Exception:
        logger.exception("Ingredient phrase split failed; using regex fallback")
        split_rows = [fallback_ingredient_ner(raw) for raw in cleaned]
        for index, raw in enumerate(cleaned):
            ingredient, base = split_rows[index]
            logger.info(
                "split line=%s raw=%r ingredient=%r ner=%r fallback=%r source=fallback",
                index,
                raw,
                ingredient,
                base,
                ingredient,
            )
    while len(split_rows) < len(cleaned):
        raw = cleaned[len(split_rows)]
        filled = fallback_ingredient_ner(raw)
        logger.info(
            "split line=%s raw=%r ingredient=%r ner=%r fallback=%r source=fallback",
            len(split_rows),
            raw,
            filled[0],
            filled[1],
            filled[0],
        )
        split_rows.append(filled)

    phrase_cache: dict[str, list[CatalogIngredient]] = {}
    jobs: list[dict[str, Any]] = []
    for index, raw in enumerate(cleaned):
        fallback_ingredient, fallback_ner = fallback_ingredient_ner(raw)
        ingredient, base = _as_ingredient_ner(
            split_rows[index],
            fallback_ingredient,
        )
        if not ingredient:
            ingredient, base = fallback_ingredient, fallback_ner
        if not base:
            base = ingredient
        if splitter is not llm_split_phrases:
            logger.info(
                "split line=%s raw=%r ingredient=%r ner=%r fallback=%r source=%s",
                index,
                raw,
                ingredient,
                base,
                fallback_ingredient,
                "llm" if ingredient else "fallback",
            )
        queries = peel_toward_ner(ingredient, base)
        groups = []
        for phrase in queries:
            if phrase not in phrase_cache:
                phrase_cache[phrase] = search_catalog_ilike(catalog, phrase)
            hits = phrase_cache[phrase]
            groups.append({"phrase": phrase, "candidates": hits})
            if hits:
                break
        jobs.append(
            {
                "line_index": index,
                "raw": raw,
                "ingredient": ingredient,
                "ner": base,
                "phrases": groups,
            }
        )
        logger.info(
            "map line=%s raw=%r ingredient=%r ner=%r queries=%s",
            index,
            raw,
            ingredient,
            base,
            [(group["phrase"], len(group["candidates"])) for group in groups],
        )

    try:
        if judge_fn is None:
            mapped_ids = heuristic_judge_lines(jobs)
        else:
            mapped_ids = judge_fn(jobs)
    except Exception:
        logger.exception("Ingredient judge failed; using first catalog hit")
        mapped_ids = heuristic_judge_lines(jobs)
    while len(mapped_ids) < len(jobs):
        mapped_ids.append(None)

    unit_jobs: list[dict[str, Any]] = []
    resolved_ingredients: list[CatalogIngredient | None] = []
    failed: list[str] = []

    for job, mapped_id in zip(jobs, mapped_ids):
        raw = str(job["raw"])
        parsed = ParsedIngredient(raw)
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
        if parsed.grams_explicit is not None:
            continue
        unit_jobs.append(
            {
                "line_index": job["line_index"],
                "raw": raw,
                "ingredient": ingredient,
            }
        )

    sequence_by_line: dict[int, Optional[int]] = {}
    if unit_jobs:
        try:
            sequences = unit_picker(unit_jobs)
        except Exception:
            logger.exception("Ingredient unit LLM failed; using portion heuristic")
            sequences = heuristic_unit_lines(unit_jobs)
        while len(sequences) < len(unit_jobs):
            sequences.append(None)
        sequence_by_line = {
            job["line_index"]: seq for job, seq in zip(unit_jobs, sequences)
        }

    ner_out: list[str] = []
    pending: list[dict[str, Any]] = []

    for job, ingredient in zip(jobs, resolved_ingredients):
        raw = str(job["raw"])
        if ingredient is None:
            continue
        parsed = ParsedIngredient(raw)
        portion = None
        grams_path = "explicit_grams"
        if parsed.grams_explicit is None:
            sequence_number = sequence_by_line.get(job["line_index"])
            portion = find_portion_by_sequence(ingredient.portions, sequence_number)
            if portion is not None:
                grams_path = "unit_llm"
            else:
                portion = heuristic_pick_portion(parsed, ingredient.portions)
                grams_path = "unit_heuristic" if portion is not None else "unresolved"
        resolved = grams_from_portion(parsed, portion)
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
        grams_before_clamp = grams
        grams = apply_state_correction(parsed, ingredient.name, grams, category)
        logger.info(
            "map line=%s raw=%r food=%s grams_path=%s qty=%s unit=%r grams=%s state_correction=%s",
            job["line_index"],
            raw,
            _food_label(ingredient),
            grams_path,
            quantity,
            stored_unit,
            grams,
            grams != grams_before_clamp,
        )
        ner_out.append(str(job.get("ner") or "") or ingredient.natural_name)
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
