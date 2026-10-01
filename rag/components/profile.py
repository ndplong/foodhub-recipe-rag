from typing import Any, Dict, Optional
from .state import UserProfile

BULKING_GOALS = {"gain_weight", "build_muscle"}
MACRO_SLACK_CAP = 1.3   # one meal may exceed its even share of the daily cap by 30%
MACRO_SLACK_MIN = 0.7   # one meal may fall 30% short of its share of daily protein

_PII_KEYS = ("name", "email", "full_name", "username")


def parse_user_profile(raw: Any) -> UserProfile:
    """Validate inbound profile dict; salvage per-field if one value is bad."""
    if not isinstance(raw, dict):
        raw = {}
    cleaned = {k: v for k, v in raw.items() if k not in _PII_KEYS}
    try:
        return UserProfile.model_validate(cleaned)
    except Exception as e:
        print(f"--- PROFILE WARNING: invalid user_profile ({e}); salvaging valid fields ---")
    good = {}
    for key in [*UserProfile.model_fields, "diets", "diet"]:
        if key not in cleaned:
            continue
        try:
            UserProfile.model_validate({key: cleaned[key]})
            good[key] = cleaned[key]
        except Exception:
            print(f"--- PROFILE WARNING: dropping invalid field {key!r} ---")
    try:
        return UserProfile.model_validate(good)
    except Exception:
        return UserProfile()


def get_profile(state) -> UserProfile:
    return parse_user_profile(state.get("user_profile") or {})


def derive_meal_macro_args(p: UserProfile, beverage: Optional[str] = None) -> Dict[str, float]:
    """Daily targets -> per-serving filter args for suggest_recipe.
    Kept OUT of state['target_*'] on purpose: those drive scale_macros_node,
    validation and forced modification, and profile targets must not trigger them."""
    if beverage:  # a protein floor would wipe out every drink
        return {}
    n = max(p.meals_per_day, 1)
    args: Dict[str, float] = {}
    if p.primary_goal not in BULKING_GOALS:
        for field, key in (
            ("target_calories", "target_calories_max"),
            ("target_carbs", "target_carbs_max"),
            ("target_fat", "target_fat_max"),
        ):
            val = getattr(p, field)
            if val:
                args[key] = round(val / n * MACRO_SLACK_CAP)
    if p.target_protein:
        args["target_protein_min"] = round(p.target_protein / n * MACRO_SLACK_MIN)
    return args


def build_personalization(state) -> Dict[str, Any]:
    p = get_profile(state)
    return {
        "excluded_ingredients": p.excluded_ingredients,
        "preferred_terms": p.favorite_foods,
        "disliked_ingredients": p.disliked_ingredients,
        "macro_args": derive_meal_macro_args(p, state.get("beverage")),
    }

SLOT_SHARES = {"breakfast": 0.25, "lunch": 0.35, "dinner": 0.40}


def slot_macro_args(slot, calorie_target=None, protein_target=None, primary_goal=None) -> Dict[str, float]:
    """Daily targets -> per-serving filter args for one meal slot (meal planner)."""
    share = SLOT_SHARES.get(slot)
    if not share:
        return {}
    args: Dict[str, float] = {}
    if calorie_target and primary_goal not in BULKING_GOALS:
        args["target_calories_max"] = round(calorie_target * share * MACRO_SLACK_CAP)
    if protein_target:
        args["target_protein_min"] = round(protein_target * share * MACRO_SLACK_MIN)
    return args


def format_substitution_prefs(state) -> str:
    """Soft preferences for the modification-strategies prompt."""
    p = get_profile(state)
    clip = lambda xs: ", ".join(x[:40] for x in xs[:30])
    lines = []
    if p.disliked_ingredients:
        lines.append(f"Dislikes: {clip(p.disliked_ingredients)}")
    return "\n".join(lines) or "None saved."

def _join(xs, limit=30, width=40) -> str:
    return ", ".join(" ".join(str(x).split())[:width] for x in xs[:limit])

def format_profile_for_prompt(state) -> str:
    """Readable, PII-free replacement for str(state['user_profile'])."""
    p = get_profile(state)
    hard, goals, soft = [], [], []

    if p.dietary_restrictions:
        hard.append(f"Diets: {', '.join(p.dietary_restrictions)}")
    if p.excluded_ingredients:
        hard.append(f"Allergies / never include: {_join(p.excluded_ingredients, limit=50)}")

    if p.primary_goal:
        goals.append(f"Primary goal: {p.primary_goal.replace('_', ' ')}")
    daily = [
        f"{label} {val}{unit}"
        for label, val, unit in (
            ("calories", p.target_calories, " kcal"),
            ("protein", p.target_protein, "g"),
            ("carbs", p.target_carbs, "g"),
            ("fat", p.target_fat, "g"),
        ) if val
    ]
    if daily:
        goals.append("Daily targets (context only, per DAY not per recipe): " + ", ".join(daily))

    if p.favorite_foods:
        soft.append(f"Likes: {_join(p.favorite_foods)}")
    if p.disliked_ingredients:
        soft.append(f"Dislikes (avoid if possible): {_join(p.disliked_ingredients)}")
    if p.cooking_skill:
        soft.append(f"Cooking skill: {p.cooking_skill}")

    if not (hard or goals or soft):
        return "No saved profile."
    out = []
    if hard:  out.append("HARD CONSTRAINTS (never violate):\n- " + "\n- ".join(hard))
    if goals: out.append("GOALS:\n- " + "\n- ".join(goals))
    if soft:  out.append("SOFT PREFERENCES:\n- " + "\n- ".join(soft))
    return "\n".join(out)