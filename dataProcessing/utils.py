import ast
import json
import os

from parsing import ParsedIngredient
from nlp_utils import (
    CATEGORY_DEFAULTS,
    CATEGORY_MAX_PER_SERVING,
    DEFAULT_PROPS,
    DIET_RULES,
    STANDARD_ABSOLUTE_WEIGHTS,
    VOLUME_MULTIPLIERS,
)
from config import LOG_FILES

def log_jsonl(path, data):
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(data) + "\n")


def load_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def parse_str(x):
    try:
        return ast.literal_eval(x)
    except Exception:
        return [item.strip() for item in str(x).split(",") if item.strip()]

def resolve_props(clean_key, ing_id, registry):
    props = registry.get(clean_key) or registry.get(str(ing_id))

    if not props:
        return DEFAULT_PROPS

    category = props.get("category")
    if category in CATEGORY_DEFAULTS:
        base = CATEGORY_DEFAULTS[category]
        merged = base.copy()
        merged.update({k: v for k, v in props.items() if k != "category"})
        return merged

    return props


def apply_state_correction(parsed: ParsedIngredient, mapped_db_name, grams, category):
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


def compute_grams(parsed: ParsedIngredient, props, title=None):
    if parsed.grams_explicit is not None:
        return parsed.grams_explicit

    if parsed.qty is None:
        return props["unquantified"]

    unit = parsed.unit

    if unit is None:
        log_jsonl(LOG_FILES["dropped_ing"], {
            "title": title,
            "raw": parsed.raw,
            "reason": "unknown_unit_fallback_piece",
        })

    if unit in STANDARD_ABSOLUTE_WEIGHTS:
        return parsed.qty * STANDARD_ABSOLUTE_WEIGHTS[unit]

    if unit in VOLUME_MULTIPLIERS:
        return parsed.qty * VOLUME_MULTIPLIERS[unit] * props["cup"]

    if unit in props:
        return parsed.qty * props[unit]

    return parsed.qty * max(props["piece"], 10.0)


def calculate_dietary_tags(recipe_title, mapped_ingredient_names):
    title = str(recipe_title or "")
    flags = {key: False for key in DIET_RULES.keys()}

    if title:
        if DIET_RULES["alcohol"].search(title) and not DIET_RULES["alcohol_safe"].search(title):
            flags["alcohol"] = True
        if DIET_RULES["beverage"].search(title) and not DIET_RULES["beverage_safe"].search(title):
            flags["beverage"] = True

    for item in mapped_ingredient_names:
        if not item:
            continue

        for rule_name, pattern in DIET_RULES.items():
            if rule_name.endswith("_safe"):
                continue

            if pattern.search(item):
                if rule_name == "dairy" and DIET_RULES["dairy_safe"].search(item):
                    continue
                if rule_name == "egg" and DIET_RULES["egg_safe"].search(item):
                    continue
                if rule_name == "gluten" and DIET_RULES["gluten_safe"].search(item):
                    continue
                if rule_name == "nut" and DIET_RULES["nut_safe"].search(item):
                    continue
                flags[rule_name] = True

    is_veg = not flags["meat"] and not flags["seafood"]
    internal_booleans = {
        "is_dairy_free": not flags["dairy"],
        "is_egg_free": not flags["egg"],
        "is_gluten_free": not flags["gluten"],
        "is_nut_free": not flags["nut"],
        "is_vegetarian": is_veg,
        "is_pescetarian": not flags["meat"],
        "is_vegan": is_veg and not flags["dairy"] and not flags["egg"] and not flags["honey"],
        "is_beverage": flags["beverage"] or flags["alcohol"],
        "is_alcoholic": flags["alcohol"],
    }

    display_map = {
        "is_dairy_free": "Dairy Free",
        "is_egg_free": "Egg Free",
        "is_gluten_free": "Gluten Free",
        "is_nut_free": "Nut Free",
        "is_vegan": "Vegan",
        "is_vegetarian": "Vegetarian",
        "is_pescetarian": "Pescetarian",
        "is_beverage": "Beverage",
        "is_alcoholic": "Alcoholic",
    }

    return [display_map[key] for key, is_true in internal_booleans.items() if is_true]


def apply_adaptive_clamps(recipe_items):
    # 1. Exclude liquids from serving estimation to prevent heavy broths from skewing it
    solid_weight = sum(item["grams"] for item in recipe_items if item["category"] not in ["liquid", "oil", "sauce_condiment"])
    
    # 2. Base servings on solids (approx 350g of solids per meal)
    estimated_servings = max(1, round(solid_weight / 350))
    
    # 3. THE SAFETY MEASURE: Hard cap servings so an error doesn't cause a runaway multiplier
    estimated_servings = min(estimated_servings, 12) 

    clamped_items = []

    for item in recipe_items:
        # 4. Now the multiplier is safe and grounded
        max_allowed = CATEGORY_MAX_PER_SERVING.get(item["category"], 300) * estimated_servings
        final_grams = min(item["grams"], max_allowed)

        clamped_items.append({
            "mapped_id": item["id"],
            "mapped_name": item["name"],
            "total_grams": round(final_grams, 2),
            "grams_per_serving": round(final_grams / estimated_servings, 2),
        })

    return clamped_items, estimated_servings