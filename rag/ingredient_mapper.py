"""Map free-text English ingredient lines to USDA catalog + grams.

Cascade: LLM splits each line into longest→shortest phrases, ILIKE-search
the CSV catalog (limit 5), then one batched LLM judge picks an id + USDA
portion (or rejects and falls through to a shorter phrase).

Grams come from the chosen foodPortion (qty × grams/amount), or from an
explicit gram/oz/lb weight on the line. ner_to_id_cache and Qdrant are
not used. unit_cache.json is only used for culinary category clamps.
"""

from __future__ import annotations

import csv
import fractions
import json
import logging
import re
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

SEARCH_LIMIT = 5
_BRAND_MARKERS = ("kfc", "popeyes", "cracker barrel", "mcdonald")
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
    unit_conversions: dict = field(default_factory=dict)
    portions: list[dict[str, Any]] = field(default_factory=list)
    nutrition: dict[str, float] = field(default_factory=dict)


@dataclass
class CatalogIndex:
    by_id: dict[int, CatalogIngredient]
    by_lower: dict[str, list[CatalogIngredient]]
    rows: list[CatalogIngredient]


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
    unit: str = Field(
        default="",
        description="Exact portion.unit of the chosen candidate, or empty if rejected.",
    )


class LineJudgeResult(BaseModel):
    lines: list[LineJudgePick]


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
    for item in data:
        if not isinstance(item, dict):
            continue
        unit = str(item.get("unit") or "").strip()
        if not unit:
            continue
        try:
            grams = float(item.get("grams"))
            amount = float(item.get("amount") or 1.0)
        except (TypeError, ValueError):
            continue
        if grams <= 0 or amount <= 0:
            continue
        out.append({"unit": unit, "amount": amount, "grams": grams})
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
    by_lower: dict[str, list[CatalogIngredient]] = {}
    rows: list[CatalogIngredient] = []
    if not path.is_file():
        logger.warning("Ingredients CSV missing at %s", path)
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
            item = CatalogIngredient(
                id=fdc_id,
                name=name,
                natural_name=natural,
                portions=_parse_portions_cell(row.get("portions")),
                nutrition=_nutrition_from_row(row),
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


def _is_branded(text: str) -> bool:
    lowered = str(text or "").lower()
    return any(marker in lowered for marker in _BRAND_MARKERS)


def _tokens(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(str(text or "").lower()))


def _stems(token: str) -> set[str]:
    token = str(token or "").lower()
    out = {token}
    if token.endswith("s") and len(token) > 3:
        out.add(token[:-1])
    return out


def _tokens_covered(needed: set[str], haystack: set[str]) -> bool:
    if not needed:
        return False
    stems: set[str] = set()
    for token in haystack:
        stems |= _stems(token)
    return all(_stems(token) & stems for token in needed)


def _row_matches_query(query: str, row: CatalogIngredient) -> bool:
    natural = (row.natural_name or "").lower()
    name = (row.name or "").lower()
    if query in natural or query in name:
        return True
    return _tokens_covered(_tokens(query), _tokens(natural) | _tokens(name))


def _search_rank(query: str, row: CatalogIngredient) -> tuple:
    q = query.lower().strip()
    natural = (row.natural_name or "").lower()
    name = (row.name or "").lower()
    q_tokens = _tokens(q)
    head = name.split(",", 1)[0]
    extra_head = len(_tokens(head) - q_tokens)
    extra = len((_tokens(natural) | _tokens(name)) - q_tokens)
    branded = 1 if (_is_branded(natural) or _is_branded(name)) and not _is_branded(q) else 0
    return (
        0 if natural == q else 1,
        extra_head,
        0 if q in natural else 1,
        branded,
        extra,
        len(natural),
        len(name),
    )


def search_catalog_ilike(
    catalog: CatalogIndex,
    query: str,
    limit: int = SEARCH_LIMIT,
) -> list[CatalogIngredient]:
    q = str(query or "").lower().strip()
    if not q:
        return []
    hits = [row for row in catalog.rows if _row_matches_query(q, row)]
    hits.sort(key=lambda row: _search_rank(q, row))
    return hits[: max(0, limit)]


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


def find_portion(portions: list[dict[str, Any]], unit: str | None) -> dict[str, Any] | None:
    wanted = str(unit or "").strip().lower()
    if not wanted:
        return None
    aliases = {"grams": "g", "gram": "g", "tsps": "tsp", "tbsps": "tbsp", "cups": "cup"}
    wanted = aliases.get(wanted, wanted)
    for item in portions:
        if str(item.get("unit") or "").strip().lower() == wanted:
            return item
    return None


def grams_from_pick(
    parsed: ParsedIngredient,
    ingredient: CatalogIngredient,
    unit: str | None,
) -> tuple[float, float, str] | None:
    """Return (grams, quantity, unit) used for this line, or None if unresolvable."""
    qty = parsed.qty if parsed.qty is not None else 1.0
    if parsed.grams_explicit is not None:
        grams = float(parsed.grams_explicit)
        return grams, grams, "g"
    portion = find_portion(ingredient.portions, unit)
    if portion is None and parsed.unit:
        portion = find_portion(ingredient.portions, parsed.unit)
    if portion is None and str(unit or "").strip().lower() in {"g", "gram", "grams"}:
        return float(qty), float(qty), "g"
    if portion is None and ingredient.portions:
        portion = ingredient.portions[0]
    if portion is None:
        return None
    amount = float(portion.get("amount") or 1.0) or 1.0
    grams = qty * (float(portion["grams"]) / amount)
    return grams, float(qty), str(portion["unit"])


def _format_portion(item: dict[str, Any]) -> str:
    return f"{item['unit']} amount={item['amount']} grams={item['grams']}"


def _format_candidate(row: CatalogIngredient) -> str:
    if row.portions:
        portion_text = "; ".join(_format_portion(p) for p in row.portions)
    else:
        portion_text = "none (only unit g is valid if the line has an explicit gram weight)"
    return (
        f"    id={row.id} natural_name={row.natural_name!r} "
        f"name={row.name!r} portions=[{portion_text}]"
    )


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


def fallback_phrases(raw: str) -> list[str]:
    cleaned = clean_search_text(raw)
    return [cleaned] if cleaned else []


def llm_split_phrases(lines: list[str]) -> list[list[str]]:
    from rag.components.models import small_llm
    from rag.components.prompts import ingredient_phrase_split_prompt

    numbered = "\n".join(f"{index}: {line}" for index, line in enumerate(lines))
    chain = ingredient_phrase_split_prompt | small_llm.with_structured_output(
        PhraseSplitResult, method="json_schema", strict=True
    )
    result: PhraseSplitResult = chain.invoke({"numbered_lines": numbered})
    by_index = {item.line_index: item.phrases for item in result.lines}
    out: list[list[str]] = []
    for index, raw in enumerate(lines):
        fallback = fallback_phrases(raw)
        out.append(normalize_phrases(by_index.get(index) or [], fallback[0] if fallback else ""))
    return out


def heuristic_judge_lines(
    jobs: list[dict[str, Any]],
) -> list[tuple[Optional[int], Optional[str]]]:
    """Longest phrase with hits: first non-branded candidate, first matching portion."""
    picks: list[tuple[Optional[int], Optional[str]]] = []
    for job in jobs:
        parsed = ParsedIngredient(str(job["raw"]))
        chosen: CatalogIngredient | None = None
        for group in job["phrases"]:
            candidates: list[CatalogIngredient] = group["candidates"]
            if not candidates:
                continue
            chosen = next(
                (
                    row
                    for row in candidates
                    if not _is_branded(row.natural_name) and not _is_branded(row.name)
                ),
                candidates[0],
            )
            break
        if chosen is None:
            picks.append((None, None))
            continue
        unit = ""
        if parsed.grams_explicit is not None:
            unit = "g"
        elif chosen.portions:
            portion = None
            if parsed.unit:
                portion = find_portion(chosen.portions, parsed.unit)
            if portion is None:
                portion = find_portion(chosen.portions, "piece") or find_portion(
                    chosen.portions, "cup"
                )
            if portion is None:
                portion = chosen.portions[0]
            unit = str(portion["unit"])
        picks.append((chosen.id, unit or None))
    return picks


def llm_judge_lines(jobs: list[dict[str, Any]]) -> list[tuple[Optional[int], Optional[str]]]:
    from rag.components.models import small_llm
    from rag.components.prompts import ingredient_cascade_judge_prompt

    chain = ingredient_cascade_judge_prompt | small_llm.with_structured_output(
        LineJudgeResult, method="json_schema", strict=True
    )
    result: LineJudgeResult = chain.invoke(
        {"candidate_body": format_judge_prompt_body(jobs)}
    )
    by_index = {item.line_index: item for item in result.lines}
    picks: list[tuple[Optional[int], Optional[str]]] = []
    for job in jobs:
        item = by_index.get(job["line_index"])
        if item is None or item.mapped_id < 0:
            picks.append((None, None))
            continue
        unit = str(item.unit or "").strip() or None
        picks.append((item.mapped_id, unit))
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
    judge_fn: Optional[
        Callable[[list[dict[str, Any]]], list[tuple[Optional[int], Optional[str]]]]
    ] = None,
) -> tuple[list[str], list[str], list[dict[str, Any]], int]:
    del ner  # kept for callers; cascade does not use dataset NER as an id source
    cleaned = [str(line).strip() for line in lines if str(line).strip()]
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one ingredient line is required",
        )

    if catalog is None:
        catalog = load_catalog_index()

    splitter = split_fn or llm_split_phrases
    judge = judge_fn or llm_judge_lines

    try:
        phrase_lists = splitter(cleaned)
    except Exception:
        logger.exception("Ingredient phrase split failed; using regex fallback")
        phrase_lists = [fallback_phrases(raw) for raw in cleaned]
    while len(phrase_lists) < len(cleaned):
        phrase_lists.append(fallback_phrases(cleaned[len(phrase_lists)]))

    phrase_cache: dict[str, list[CatalogIngredient]] = {}
    jobs: list[dict[str, Any]] = []
    for index, raw in enumerate(cleaned):
        fallback = fallback_phrases(raw)
        phrases = normalize_phrases(
            phrase_lists[index], fallback[0] if fallback else ""
        )
        groups = []
        for phrase in phrases:
            if phrase not in phrase_cache:
                phrase_cache[phrase] = search_catalog_ilike(catalog, phrase)
            groups.append({"phrase": phrase, "candidates": phrase_cache[phrase]})
        jobs.append({"line_index": index, "raw": raw, "phrases": groups})

    try:
        picks = judge(jobs)
    except Exception:
        logger.exception("Ingredient judge LLM failed; using longest-phrase heuristic")
        picks = heuristic_judge_lines(jobs)
    while len(picks) < len(jobs):
        picks.append((None, None))

    failed: list[str] = []
    ner_out: list[str] = []
    pending: list[dict[str, Any]] = []

    for job, (mapped_id, unit) in zip(jobs, picks):
        raw = str(job["raw"])
        parsed = ParsedIngredient(raw)
        allowed = _allowed_ids(job)
        ingredient = allowed.get(int(mapped_id)) if mapped_id is not None else None
        if ingredient is None:
            failed.append(raw)
            continue
        resolved = grams_from_pick(parsed, ingredient, unit)
        if resolved is None:
            failed.append(raw)
            continue
        grams, quantity, stored_unit = resolved
        category = category_for_mapped_id(ingredient.id)
        grams = apply_state_correction(parsed, ingredient.name, grams, category)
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
