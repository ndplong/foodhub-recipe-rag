from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import (
    small_llm,
    qdrant_client,
    turn_decision_llm,
    intent_llm_base,
    nlp,
    embedding_model
)
from .state import (
    SystemState,
    RecipeConstraints,
    SingleModification,
    RecipeModifications,
    ModificationStrategyOptions,
    ModificationCoherenceCheck,
    BatchSelectionItem,
    BatchIngredientSelection,
    RecipeSteps,
    AmbiguousStepFix,
    DIET_RELAX_PRIORITY,
    NEGATIVE_DIET_TAGS,
)
from .tools import (
    search_ingredient_hybrid_batch,
    calculate_nutrition,
    search_recipes_batch,
)
from rag.components.personalize import (
    CANDIDATE_POOL,
    has_behavior,
    keep_requested_foods,
    personalize_rerank,
)
from rag.meal_suggest import merge_search_query, preference_query_terms
from .prompts import (
    turn_decision_prompt,
    gather_prompt,
    candidate_reply_prompt,
    need_selection_prompt,
    extraction_prompt,
    discuss_prompt,
    generation_prompt_title,
    generation_prompt_ingredients,
    recipe_intro_prompt,
    modification_strategies_prompt,
    modification_coherence_prompt,
    modification_options_reply_prompt,
    short_summarization_prompt,
    batch_ingredient_selection_prompt,
    modification_steps_prompt,
    ambiguous_step_fix_prompt,
    rejection_prompt,
)
from .profile import get_profile, build_personalization, format_profile_for_prompt, format_substitution_prefs
from .explanations import recommendation_reason
from config import INGREDIENT_COLLECTION_NAME
from .language import (
    is_vietnamese,
    reply_language_from_state,
)
from rag.recipe_translation import fetch_recipe_translation, localized_recipe_copy
import re
from difflib import SequenceMatcher
import numpy as np
from typing import Optional, List
import fractions
import os
import json
import traceback

# A request is classified by the FURTHEST stage it reached, not by summing
# individual node names — a single request can chain straight through
# bind_recipe -> nutrition_engine -> propose_modifications (e.g. user picks
# a recipe and asks for a mod in the same message), and all of that belongs
# to "propose_mod", not "suggest".
PHASE_TRIGGER_NODES = {
    "apply_mod": {"apply_modification"},
    "propose_mod": {"propose_modifications", "modification_options_reply"},
}
# Checked in this order — first match wins.
PHASE_PRECEDENCE = ["apply_mod", "propose_mod"]

def _recent_humans(state, n: int = 2) -> list:
    """Last n user messages, no matter how many AI messages sit between them."""
    humans = [m for m in (state.get("messages") or []) if isinstance(m, HumanMessage)]
    return humans[-n:]


def _trim_history(messages, n: int = 6, ai_max_chars: int = 800) -> list:
    """Last n messages, with long assistant replies (full recipes) clipped."""
    out = []
    for m in (messages or [])[-n:]:
        if isinstance(m, AIMessage) and isinstance(m.content, str) and len(m.content) > ai_max_chars:
            m = AIMessage(content=m.content[:ai_max_chars] + " …")
        out.append(m)
    return out

def classify_request_phase(request_node_latencies: dict) -> str:
    """Classify a single request (the nodes that fired during ONE
    run_agent_turn call) by the furthest phase it reached."""
    executed_nodes = set(request_node_latencies.keys())
    for phase in PHASE_PRECEDENCE:
        if executed_nodes & PHASE_TRIGGER_NODES[phase]:
            return phase
    return "suggest"  # never reached propose/apply — pure suggest/retrieval/chat turn

DIET_RULES_MAP = {
    "Vegan": "- Compliant: Plant-based foods, fruits, vegetables, grains, legumes, nuts, seeds, mushrooms, vegetable oils, water, dry spices.\n- VIOLATIONS: Animal meats, poultry, fish, seafood, dairy (milk, butter, cheese, cream, sour cream, yogurt), eggs, honey, gelatin, lard.",
    "Vegetarian": "- Compliant: Plant-based foods, dairy (milk, butter, cheese, cream, yogurt), eggs, honey, fruits, vegetables, grains, legumes, nuts, seeds.\n- VIOLATIONS: Animal meats, poultry, fish, seafood, gelatin, lard, meat/fish/poultry-based broths or stocks, wine, beer, and other alcoholic beverages.",
    "Pescetarian": "- Compliant: Plant-based foods, dairy, eggs, fish, shellfish, seafood.\n- VIOLATIONS: Land animal meats (beef, pork, lamb), poultry (chicken, turkey).",
    "Gluten Free": "- Compliant: Rice, corn, potatoes, quinoa, meats, fish, eggs, dairy, fruits, vegetables, pure oils, and gluten-free flours (rice flour, almond flour, sorghum flour, cottonseed flour, corn flour, oat flour if certified GF).\n- VIOLATIONS: Wheat, barley, rye, wheat/barley/rye-derived flour, traditional wheat pasta, bread, soy sauce (unless GF), seitan, breading.",
    "Dairy Free": "- Compliant: Plant-based foods, meats, fish, eggs, plant milks, plant oils.\n- VIOLATIONS: Milk, buttermilk, butter, cheese, heavy cream, yogurt, sour cream, ghee, whey.",
    "Nut Free": "- Compliant: Grains, seeds, beans, meats, fish, dairy, fruits, vegetables, seed oils.\n- VIOLATIONS: Peanuts, tree nuts (almonds, walnuts, cashews), peanut butter, nut oils.",
    "Alcoholic": "- Compliant: Contains or allows wine, beer, liquor, spirits, cooking alcohol.",
    "Non-Alcoholic": "- Compliant: Water, juices, sodas, vinegars.\n- VIOLATIONS: Wine, beer, cooking wine, spirits, liqueurs."
}

DIET_TAG_MAP = {
    "Vegan": "Vegan",
    "Vegetarian": "Vegetarian",
    "Pescetarian": "Pescetarian",
    "Gluten Free": "Gluten Free",
    "Dairy Free": "Dairy Free",
    "Nut Free": "Nut Free",
    "Alcoholic": "Alcoholic",
    "Non-Alcoholic": "Non-Alcoholic",
}

DIET_KEYWORDS = {
    "Vegan": ["vegan"],
    "Vegetarian": ["vegetarian"],
    "Pescetarian": ["pescetarian", "pescatarian"],
    "Gluten Free": ["gluten"],
    "Dairy Free": ["dairy", "lactose"],
    "Nut Free": ["nut"],
    "Alcoholic": ["alcohol"],
    "Non-Alcoholic": ["alcohol"],
}

_UNIT_WORDS = (
    r"cups?|tbsp|tsp|tablespoons?|teaspoons?|ounces?|oz|pounds?|lbs?|grams?|g|"
    r"packages?|cans?|pinch|dash|large|medium|small|chopped|sliced|diced|minced|"
    r"fresh|optional"
)

NON_ALCOHOLIC_PATTERN = re.compile(r"non[\s-]?alcoholic|alcohol[\s-]?free|no alcohol|without alcohol")

NUT_FREE_PATTERN = re.compile(r"\bnuts?\b(?!\s*(butter|milk))|nut[\s-]?free|nut allergy|allergic to nuts")

def _diet_mentioned(diet_key: str, text: str) -> bool:
    keywords = DIET_KEYWORDS.get(diet_key, [diet_key.lower()])
    if diet_key == "Nut Free":
        return bool(NUT_FREE_PATTERN.search(text))
    if not any(kw in text for kw in keywords):
        return False
    if diet_key == "Non-Alcoholic":
        return bool(NON_ALCOHOLIC_PATTERN.search(text))
    if diet_key == "Alcoholic":
        return not NON_ALCOHOLIC_PATTERN.search(text)
    return True


def split_diet_tags(diets):
    """Separate requested diets into (positive_tags, negative_tags): positive
    tags must be present on the item, negative tags must be absent."""
    positive, negative = [], []
    for d in diets or []:
        if d in NEGATIVE_DIET_TAGS:
            negative.append(NEGATIVE_DIET_TAGS[d])
        else:
            tag = DIET_TAG_MAP.get(d)
            if tag:
                positive.append(tag)
    return positive, negative

def resolve_requested_diets(state: SystemState) -> tuple[list, str]:
    """Single source of truth for 'what diet(s) apply to this turn'.
    Order: explicit state.diets -> diet named in the last few user messages
    -> user_profile fallback. Returns (diets, source_label).

    validate_recipe_node MUST use this exact resolution, not a hand-copied
    subset — an out-of-sync copy here previously meant the deterministic
    diet check silently no-op'd whenever the diet was only detectable via
    the message scan (state.diets empty), passing recipes that still
    contained meat/dairy for a vegan request.
    """
    requested_diets = [d for d in (state.get("diets") or []) if d and d != "None"]
    if requested_diets:
        return requested_diets, "extract_constraints"

    recent_user_text = " ".join(
        str(m.content) for m in state.get("messages", [])[-6:]
        if isinstance(m, HumanMessage)
    ).lower()
    requested_diets = [d for d in DIET_TAG_MAP if _diet_mentioned(d, recent_user_text)]
    if requested_diets:
        return requested_diets, "recent_user_message_scan"

    profile_diets = get_profile(state).dietary_restrictions
    if profile_diets:
        return profile_diets, "user_profile_fallback"

    return [], "unresolved"

GENERIC_INGREDIENT_WORDS = {
    "raw", "fresh", "dried", "cooked", "with", "salt", "salted", "sweet",
    "without", "added", "canned", "part", "skim", "reduced", "whole",
    "light", "regular", "table", "plain", "natural", "prepared",
    "inch", "inches", "pound", "pounds", "ounce", "ounces", "gram", "grams",
    "slice", "slices", "cube", "cubes", "cut", "piece", "pieces",
    "clove", "cloves", "sprig", "sprigs", "stick", "sticks",
    "package", "packages", "box", "boxes", "can", "cans", "jar", "jars",
    "bottle", "bottles", "container", "containers", "bunch", "bunches",
}

SHORT_INGREDIENT_WORDS = {"nut", "nuts", "soy", "egg", "eggs", "fat", "oil", "ham", "cod"}

_NEG = r"(?<!don't )(?<!do not )(?<!dont )(?<!never )(?<!not )(?<!no need to )"

REMOVAL_PATTERN = re.compile(_NEG + r"\b(?:"
    r"remov\w*|omit\w*|eliminat\w*|exclud\w*|delet\w*|ditch\w*|skip\w*|"
    r"take(?:n)?\s+(?:out|off)|taking\s+(?:out|off)|leave(?:\s+it)?\s+(?:out|off)|leaving\s+(?:out|off)|"
    r"cut\s+out|get(?:ting)?\s+rid\s+of|drop\s+(?:the|all|any)|hold\s+the|"
    r"without|no\s+more(?!\s+than)|"
    r"no\s+(?!more\b|longer\b|need\b|problem\b|thanks\b|thank\b|worries\b)[a-z]+|"
    r"(?:don'?t|do\s+not|can'?t|cannot)\s+(?:want|need|like|have|eat)|"
    r"allerg\w*|intoleran\w*|avoid\w*"
    r")\b", re.I)

REDUCTION_PATTERN = re.compile(_NEG + r"\b(?:"
    r"less|fewer|reduc\w*|decreas\w*|minimi[sz]\w*|lighter|smaller|halv\w*|half|"
    r"lower\s+(?:the|its|amount)|"
    r"tone[sd]?\s+down|toning\s+down|cut(?:ting)?\s+(?:\w+\s+){0,3}?(?:back|down)|scal\w*\s+back|"
    r"(?:go\s+)?(?:easy|light)\s+on|ease\s+up\s+on|not\s+(?:as|so)\s+much|"
    r"too\s+(?:much|salty|sweet|sugary|rich|greasy|oily|fatty|heavy|tangy|sour|bitter|spicy|garlicky|cheesy|creamy|buttery|strong)"
    r")\b", re.I)

SUBSTITUTION_PATTERN = re.compile(
    r"\b(?:swap\w*|replac\w*|substitut\w*|instead\s+of|in\s+place\s+of)\b", re.I)

# Single-word lemmas to strip when pulling ingredient nouns out of the request
SIGNAL_STOP_LEMMAS = {
    "remove", "omit", "skip", "eliminate", "exclude", "delete", "ditch", "without",
    "allergic", "allergy", "intolerant", "avoid",
    "less", "fewer", "reduce", "decrease", "lower", "lighter", "minimize", "smaller",
    "halve", "half", "much", "bit", "little", "touch", "easy",
}

def detect_intent(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"half[\s-]*(?:and|&)[\s-]*half", " ", t)  # ingredient, not a quantity
    wants_reduction = bool(REDUCTION_PATTERN.search(t))
    wants_removal = bool(REMOVAL_PATTERN.search(t))
    if SUBSTITUTION_PATTERN.search(t) and not wants_reduction and not wants_removal:
        return "SUBSTITUTION"
    if wants_reduction and not wants_removal:
        return "REDUCTION"
    if wants_removal and not wants_reduction:
        return "REMOVAL"
    return "AMBIGUOUS — infer from context"

SAFE_WORD_IDS = {
    173647,  # Beverages, water, tap, drinking
    174158,  # Water, bottled, generic
    173468,  # Salt, table
    170931,  # Spices, pepper, black
    170932,  # Spices, pepper, red or cayenne
    170933,  # Spices, pepper, white
    175040,  # Leavening agents, baking soda
    172803,  # Leavening agents, baking powder, double-acting, sodium aluminum sulfate
    172804,  # Leavening agents, baking powder, double-acting, straight phosphate
    172805,  # Leavening agents, baking powder, low-sodium
    175042,  # Leavening agents, yeast, baker's, compressed
    175043,  # Leavening agents, yeast, baker's, active dry
    173471,  # Vanilla extract
    172235,  # Vanilla extract, imitation, alcohol
    172236,  # Vanilla extract, imitation, no alcohol
    172237,  # Vinegar, distilled
    172240,  # Vinegar, red wine
    172241,  # Vinegar, balsamic
    173469,  # Vinegar, cider
    169698,  # Cornstarch
}

# All 42 generic "Spices, X" entries — a clean contiguous set from the CSV,
# added separately so it's easy to see/maintain as its own category.
SAFE_WORD_IDS |= {
    170917, 170918, 170919, 170920, 170921, 170922, 170923, 170924, 170925,
    170926, 170927, 170928, 170929, 170930, 170931, 170932, 170933, 170934,
    170935, 170936, 170937, 170938, 171315, 171316, 171317, 171318, 171319,
    171320, 171321, 171322, 171323, 171324, 171325, 171326, 171327, 171328,
    171329, 171330, 171331, 171332, 171333, 172231,
}

# Preferred display unit per category, checked in order. Falls through to
# the next unit if grams/that-unit rounds to something too small (<0.1).
CATEGORY_UNIT_PREFERENCE = {
    "grain": ["cup", "package", "box"],
    "noodle": ["package", "box"],
    "liquid": ["cup", "bottle", "container"],
    "oil": ["bottle", "cup"],
    "spice": ["cup"],
    "herb": ["cup"],
    "powder": ["cup", "container"],
    "produce_small": ["piece"],
    "produce_medium": ["piece"],
    "produce_large": ["piece"],
    "meat": ["piece", "package"],
    "sauce_condiment": ["bottle", "container", "cup"],
    "piece": ["piece"],
}

CATEGORY_KEYWORD_OVERRIDES = [
    ("liquid", ["broth", "water", "milk", "juice", "stock"]),
    ("sauce_condiment", ["sauce", "vinegar", "syrup", "mayonnaise", "mustard", "ketchup", "cheese"]),
    ("oil", ["oil"]),
    ("meat", ["beef", "pork", "lamb", "veal", "turkey", "chicken", "bacon",
        "sausage", "ham", "steak", "salmon", "shrimp", "tuna", "cod"]),
    ("sauce_condiment", [
        "yogurt", "sour cream", "cream cheese", "cottage cheese",
        "butter", "margarine", "nut butter", "seed butter",
        "pickle", "pickles", "jello", "creme",
    ]),
    ("liquid", ["wine", "cream", "creamer"]),
    ("powder", ["crumb", "breadcrumb"]),
    ("noodle", ["pasta", "noodle", "macaroni", "spaghetti"]),
    ("grain", ["flour", "bread", "cracker", "chickpea", "soybean"]),
    ("produce_medium", ["bell pepper", "eggplant", "sweet pepper", "tomato", "onion", "potato",
        "squash", "avocado", "avocados", "parsnip", "parsnips", "leek", "leeks",
        "okra", "corn", "pineapple", "cantaloupe", "orange", "oranges",
        "persimmon", "rhubarb", "yam", "yams"]),
    ("produce_small", ["shallot", "shallots", "ginger", "jalapeno", "green chili", "chilies"]),
    ("piece", ["egg", "eggs"]),
    ("spice", ["nut butter", "seed butter"]),
    ("spice", ["pepper", "zest", "nut", "nuts", "almond", "almonds",
               "walnut", "hazelnut", "peanut", "pecan", "cashew", "pistachio",
               "chestnut", "macadamia"]),
    ("herb", ["lettuce", "greens", "leaf", "leaves",
              "herb", "parsley", "cilantro", "coriander", "basil", "thyme", "mint", "dill"]),
    ("powder", ["crumb", "crumbs"]),
    ("grain", ["rice", "pasta", "noodle", "flour", "oats", "cereal", "cracker", "pea", "peas", "bean", "beans"]),
]

_UNIT_SANITY_RANGE = {
    "cup": (0.125, 8),
    "bottle": (0.5, 4),
    "box": (0.5, 4),
    "package": (0.5, 4),
    "container": (0.5, 4),
    "can": (0.3, 3),
}
VOLUME_CATEGORIES = {"spice", "herb", "powder", "sauce_condiment", "liquid", "oil"}


_CUP_SANITY = {
    "spice": (60, 300), "powder": (60, 300), "herb": (15, 120),
    "liquid": (150, 350), "oil": (150, 260), "sauce_condiment": (60, 350),
}

_SIG_KEYS = ["cup", "piece", "container", "can", "bottle", "package", "box", "unquantified"]

_KNOWN_PLACEHOLDER_SIGNATURES = {
    # meat: chicken/fish/shrimp/turkey/egg/pork/sausage/bacon/veal/ham/tuna all identical
    ("meat", (225, 100, 300, 100, 350, 300, 500, 100)),
    # sauce_condiment: mayonnaise/honey/hot sauce/soy sauce/cheese/mustard/salsa/peanut butter identical
    ("sauce_condiment", (240, 15, 300, 330, 500, 20, 400, 15)),
    # produce_large: spinach/cabbage/cauliflower/kale/pumpkin/lettuce/watermelon/squash/papaya identical
    ("produce_large", (150, 800, 800, 330, 250, 800, 1000, 200)),
    # spice: italian seasoning/coconut flakes/vanilla bean/peanut butter/margarine/chilies identical
    ("spice", (180.0, 10.0, 75.0, 75.0, 75.0, 15.0, 150.0, 10.0)),
    # spice: pepper/nutmeg/paprika/oregano/cinnamon/almond/cumin/pecan/sesame/peanut/walnut identical
    ("spice", (120, 5, 50, 50, 50, 10, 100, 5)),
    # powder: salt/sugar/flour/cornstarch/yeast/baking soda/cocoa/starch identical (salt is badly off — real ~292g/cup)
    ("powder", (120, 10, 300, 330, 250, 400, 450, 15)),
    # oil: olive oil/shortening/oil/butter/margarine/vegetable oil/canola/sesame/lard/cooking spray identical
    ("oil", (210, 20, 500, 330, 1000, 500, 500, 20)),
    # produce_medium: onion/lemon/apple/lime/celery/tomato/carrot/zucchini/orange/eggplant identical
    ("produce_medium", (150, 100, 400, 330, 250, 500, 500, 100)),
    # herb: hearts/mixed tender herbs/heads lettuce/cilantro sprigs/herb stuffing identical
    ("herb", (30.0, 4.0, 75.0, 45.0, 45.0, 75.0, 90.0, 20.0)),
}

def _is_known_placeholder(category: str, conversions: dict) -> bool:
    sig = tuple(conversions.get(k) for k in _SIG_KEYS)
    return (category, sig) in _KNOWN_PLACEHOLDER_SIGNATURES

_CULINARY_FRACTIONS = [
    (0, "0"), (1/8, "1/8"), (1/4, "1/4"), (1/3, "1/3"), (3/8, "3/8"),
    (1/2, "1/2"), (5/8, "5/8"), (2/3, "2/3"), (3/4, "3/4"), (7/8, "7/8"), (1, "1"),
]

_FINE_FRACTIONS = [
    (0, "0"), (1/4, "1/4"), (1/2, "1/2"), (3/4, "3/4"), (1, "1"),
]

_BULK_FRACTIONS = [
    (0, "0"), (1/4, "1/4"), (1/3, "1/3"), (1/2, "1/2"), (2/3, "2/3"), (3/4, "3/4"), (1, "1"),
]

DISPLAY_MACRO_KEYS = [
    "Calories (kcal)",
    "Protein (g)",
    "Fat (g)",
    "Carbohydrates (g)",
]

DAMPENED_SCALING_CATEGORIES = {"spice", "herb", "powder", "oil", "sauce_condiment"}
DAMPENING_EXPONENT = 0.5  # e.g. a 2.0x macro multiplier becomes ~1.41x for these

def _load_substitutes() -> dict:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "substitutes.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"--- KNOWN SUBSTITUTES: failed to load ({e}) — continuing without hints ---")
        return {}

KNOWN_SUBSTITUTES = _load_substitutes()

def _known_ingredients_hint(requested_diets: Optional[List[str]]) -> str:
    """Diet-compliant list when a diet is active; otherwise a small diet-agnostic
    'Common' list. Never both — avoids a diet-incompatible Common entry (e.g.
    cheddar cheese) leaking into a Dairy Free modification option."""
    if requested_diets:
        names = []
        for d in requested_diets:
            names.extend(KNOWN_SUBSTITUTES.get(d, []))
    else:
        common = KNOWN_SUBSTITUTES.get("Common", {})
        names = [n for bucket in common.values() for n in bucket]

    seen = set()
    deduped = [n for n in names if not (n in seen or seen.add(n))]
    if not deduped:
        return "(none listed — propose your own)"
    return "\n".join(f"- {n}" for n in deduped)

def _known_substitute_candidates(requested_diets: Optional[List[str]]) -> list[str]:
    """Same source data as _known_ingredients_hint, but returned as a flat,
    deduped list for embedding/ranking instead of a formatted display string."""
    if requested_diets:
        names = []
        for d in requested_diets:
            names.extend(KNOWN_SUBSTITUTES.get(d, []))
    else:
        common = KNOWN_SUBSTITUTES.get("Common", {})
        names = [n for bucket in common.values() for n in bucket]
    seen = set()
    return [n for n in names if not (n in seen or seen.add(n))]

def _ranked_known_substitutes(
    violator_names: list[str], candidate_names: list[str], threshold: float = 0.7
) -> list[list[str]]:
    """Like _best_known_substitutes, but returns every candidate above threshold,
    ranked best-first, instead of only the single best. Lets a caller skip a
    top match that's already claimed (by the strategy's own LLM-picked
    substitute, or by an earlier violator in the same strategy) and fall
    through to the next-best distinct match instead of reusing one substitute
    for two different violators."""
    if not violator_names or not candidate_names:
        return [[] for _ in violator_names]

    batch_texts = violator_names + candidate_names
    encoded = embedding_model.encode(batch_texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
    vecs = encoded["dense_vecs"]
    v_vecs = vecs[:len(violator_names)]
    c_vecs = vecs[len(violator_names):]
    c_norms = np.linalg.norm(c_vecs, axis=1)
    valid_mask = c_norms > 0

    results = []
    for v_vec in v_vecs:
        v_norm = np.linalg.norm(v_vec)
        if v_norm == 0:
            results.append([])
            continue
        sims = np.zeros(len(c_vecs))
        sims[valid_mask] = (c_vecs[valid_mask] @ v_vec) / (c_norms[valid_mask] * v_norm)
        order = np.argsort(-sims)
        results.append([candidate_names[i] for i in order if sims[i] >= threshold])
    return results

def has_ingredient_modification_intent(state: SystemState) -> bool:
    """True when the turn needs an ingredient-level change. Servings-only turns
    go through scale_servings_node instead."""
    edits = state.get("requests_ingredient_changes")

    # Servings-only turn: must win over stale/profile diets, so check it first.
    if is_servings_only_turn(state):
        print(f"--- MOD INTENT: servings-only (target_servings={state.get('target_servings')}) -> False ---")
        return False

    if state.get("diets") or state.get("excluded_ingredients"):
        return True
    if any(state.get(k) for k in ("target_calories", "target_protein", "target_carbs", "target_fat")):
        return True

    if get_profile(state).dietary_restrictions:
        return True

    if state.get("turn_action") != "modify":
        return False

    if edits is True:
        return True

    latest_text = ""
    for m in reversed(state.get("messages") or []):
        if isinstance(m, HumanMessage):
            latest_text = (m.content or "").strip()
            break
    current_ingredients = state.get("current_recipe_ingredients") or []
    if current_ingredients and find_likely_target_indices(latest_text, current_ingredients):
        return True

    return False

def is_servings_only_turn(state: SystemState) -> bool:
    """True when this turn only changes the serving count. A model-flagged edit is
    trusted only if backed by a diet/exclusion/macro or an ingredient in the recipe."""
    if not state.get("target_servings"):
        return False
    if state.get("requests_ingredient_changes") is not True:
        return True
    if (
        state.get("raw_extracted_diet")
        or state.get("excluded_ingredients")
        or any(state.get(k) for k in ("target_calories", "target_protein", "target_carbs", "target_fat"))
    ):
        return False
    latest = next((m.content for m in reversed(state.get("messages") or []) if isinstance(m, HumanMessage)), "")
    return not find_likely_target_indices(latest, state.get("current_recipe_ingredients") or [])

def _passes_semantic_safety_net(query: str, candidate_name: str, threshold: float = 0.6) -> bool:
    """Cheap backstop against bad LLM selections (e.g. 'tamari' -> 'tamarinds').
    Not a replacement for the LLM's culinary judgment — just a floor."""
    if not query or not candidate_name:
        return True
    encoded = embedding_model.encode([query.lower(), candidate_name.lower()],
                                      return_dense=True, return_sparse=False, return_colbert_vecs=False)
    vecs = encoded["dense_vecs"]
    denom = (np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1]))
    if denom == 0:
        return True
    sim = float((vecs[0] @ vecs[1]) / denom)
    return sim >= threshold

def _same_recipe(a: dict | None, b: dict | None) -> bool:
    """True when two recipe dicts refer to the same dish."""
    if not a or not b:
        return False
    aid, bid = a.get("recipe_id"), b.get("recipe_id")
    if aid is not None and bid is not None and str(aid) == str(bid):
        return True
    an = (a.get("RecipeName") or a.get("title") or "").strip().lower()
    bn = (b.get("RecipeName") or b.get("title") or "").strip().lower()
    return bool(an) and an == bn

_QTY_PREFIX_RE = re.compile(
    r'^\s*([\d\s/.\-]+(?:\s*(?:to|or)\s*[\d\s/.\-]+)?(?:\([^)]*\)\s*)?'
    r'(?:cups?|c\.?|tbsp\.?|tsp\.?|tablespoons?|teaspoons?|oz\.?|ounces?|lbs?\.?|pounds?|grams?|g|cans?|packages?|pkg\.?|sticks?)\s+(?:\([^)]*\)\s+)?)',
    re.IGNORECASE,
)

def _original_quantity_prefix(display: str) -> str:
    m = _QTY_PREFIX_RE.match(display or "")
    return m.group(1) if m else ""

def strip_quantity(display_str: str) -> str:
    """Strips leading numbers, fractions, common culinary units, and any leading
    parenthetical size descriptor (e.g. '(16 ounce)') from the original string."""
    pattern = (
        r'^[\d\s\/\.\-]+'
        r'(?:\([^)]*\)\s*)?'
        r'(?:cups?|c\.?|tbsp\.?|tsp\.?|oz\.?|ounces?|grams?|g\.?|slices?|lbs?|pounds?|pieces?|packages?|pkg\.?|cans?|medium|large|small)?\s+'
    )
    return re.sub(pattern, '', display_str, flags=re.IGNORECASE).capitalize()

def _shorten_for_prompt(name: str) -> str:
        parts = name.split(",")
        if len(parts) > 2:
            return ", ".join(part.strip() for part in parts[:2])
        return name.strip()

def find_likely_target_indices(user_request: str, current_ingredients: list, threshold: float = 0.62, exact_only: bool = False) -> list[int]:
    """Semantic match using spaCy noun-chunk extraction + BGE-M3 embeddings (batched)."""
    if not user_request or not current_ingredients:
        return []

    req_doc = nlp(user_request.lower())

    # 1. Pull out candidate noun chunks, stripped of determiners/generic filler words
    chunks = []
    for chunk in req_doc.noun_chunks:
        words = [
            tok.text for tok in chunk
            if tok.is_alpha and tok.lemma_ not in GENERIC_INGREDIENT_WORDS
            and tok.lemma_ not in SIGNAL_STOP_LEMMAS
            and tok.pos_ not in ("DET", "PRON")
        ]
        if words:
            chunks.append(" ".join(words))

    if not chunks:
        # Fallback for sentences spaCy doesn't chunk cleanly — same behavior as before.
        extracted_nouns = [
            token.text for token in req_doc
            if token.pos_ in ("NOUN", "PROPN") and token.is_alpha
            and token.lemma_ not in GENERIC_INGREDIENT_WORDS
            and token.lemma_ not in SIGNAL_STOP_LEMMAS
        ]
        chunks = [" ".join(extracted_nouns)] if extracted_nouns else [user_request.lower()]

    # 2. Collect ingredient names, keeping index alignment for those with a usable name
    names = []
    idx_map = []
    for idx, ing in enumerate(current_ingredients):
        name = (ing.get("display_string") or ing.get("natural_name") or ing.get("name") or "").strip()
        if name:
            names.append(name)
            idx_map.append(idx)

    if not names:
        return []

    matched = set()

    for chunk in chunks:
        chunk_tokens = set(re.findall(r"[a-z0-9]+", chunk.lower()))
        if not chunk_tokens:
            continue
        for idx, name in zip(idx_map, names):
            if chunk_tokens.issubset(set(re.findall(r"[a-z0-9]+", name.lower()))):
                matched.add(idx)

    if exact_only:
        return sorted(matched)

    # 3. Single batched encode call: every chunk + all ingredient names together
    batch_texts = chunks + names
    encoded = embedding_model.encode(batch_texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
    vecs = encoded['dense_vecs']

    chunk_vecs = vecs[:len(chunks)]
    ing_vecs = vecs[len(chunks):]
    ing_norms = np.linalg.norm(ing_vecs, axis=1)
    valid_mask = ing_norms > 0

    # 4. Each chunk gets its own similarity pass; any ingredient any chunk matches
    #    strongly enough is a likely target.
    for chunk_vec in chunk_vecs:
        chunk_norm = np.linalg.norm(chunk_vec)
        if chunk_norm == 0:
            continue
        similarities = np.zeros(len(ing_vecs))
        similarities[valid_mask] = (ing_vecs[valid_mask] @ chunk_vec) / (ing_norms[valid_mask] * chunk_norm)
        for i, sim in enumerate(similarities):
            if sim >= threshold:
                matched.add(idx_map[i])

    print(f"--- LIKELY TARGETS: {[names[idx_map.index(i)] for i in sorted(matched)]} for '{user_request[:60]}' ---")

    return sorted(matched)

def _kw_hit(kw: str, lower_name: str) -> bool:
    return re.search(rf"\b{re.escape(kw)}(?:e?s)?\b", lower_name) is not None


def _resolve_category(category: str, lower_name: str) -> str:
    """LLM-assigned category is a starting point, not ground truth — deterministic
    keyword rules override it when they match, since those are free and reliable."""
    for override_category, keywords in CATEGORY_KEYWORD_OVERRIDES:
        if any(_kw_hit(kw, lower_name) for kw in keywords):
            return override_category
    return category


def _snap_to_culinary_fraction(value: float, allow_fine: bool = False):
    """Snaps to common fractions without being overly rigid or generating weird 1/8ths."""
    # Round slightly to eliminate floating point noise (e.g., 2.0000000001 -> 2.0)
    value = round(value, 3)

    whole = int(value)
    remainder = round(value - whole, 3)

    # If it's a whole number or very close to it, drop the fraction entirely
    if remainder < 0.05:
        return whole, "0"
    if remainder > 0.95:
        return whole + 1, "0"

    fractions_list = _FINE_FRACTIONS if allow_fine else _BULK_FRACTIONS
    _, frac_str = min(fractions_list, key=lambda pair: abs(pair[0] - remainder))

    if frac_str == "1":
        whole += 1
        frac_str = "0"

    return whole, frac_str

def _format_volume(grams: float, cup_grams: float, name: str, category: str) -> str:
    """tsp under ~1 tbsp, tbsp up to 1/4 cup, cups above. '' = don't trust, use grams."""
    lo, hi = _CUP_SANITY.get(category, (40, 400))
    if not (lo <= cup_grams <= hi):
        return ""
    tsp = grams / (cup_grams / 48)
    if tsp < 0.2:
        return ""
    if tsp < 2.5:
        return f"{_fmt_qty(max(round(tsp * 4) / 4, 0.25), _CULINARY_FRACTIONS)} tsp {name}"
    if tsp < 12:
        tbsp = round(tsp / 3 * 2) / 2
        word = "tablespoon" if tbsp <= 1 else "tablespoons"
        return f"{_fmt_qty(tbsp, _CULINARY_FRACTIONS)} {word} {name}"
    return _format_fractional_amount(tsp / 48, "cup", "cups", name)


def _format_weight(grams: float, name: str) -> str:
    """Meat, tofu and dry pasta are written by weight in recipes (8 oz, 1 1/2 pounds)."""
    oz = grams / 28.35
    if oz < 1:
        return ""
    if round(oz) >= 16:
        return _format_fractional_amount(grams / 453.6, "pound", "pounds", name)
    return f"{round(oz)} oz {name}"

def _format_fractional_amount(value: float, unit_word: str, unit_word_plural: str, name: str, allow_fine: bool = False) -> str:
    whole, frac_str = _snap_to_culinary_fraction(value, allow_fine=allow_fine)
    
    if whole == 0 and frac_str == "0":
        return ""

    if frac_str == "0":
        amount_str = f"{whole}"
    elif whole > 0:
        amount_str = f"{whole} {frac_str}"
    else:
        amount_str = frac_str

    if not unit_word:
        return f"{amount_str} {name}".replace("  ", " ").strip()

    word = unit_word_plural if (whole > 1 or (whole == 1 and frac_str != "0")) else unit_word
    return f"{amount_str} {word} {name}".replace("  ", " ").strip()

def format_culinary_amount(name: str, grams: float, metadata: dict) -> str:
    """Converts WHOLE-RECIPE grams (not per-serving) into human-readable culinary units."""
    def _grams_fallback():
        g = int(grams) if grams % 1 == 0 else round(grams, 1)
        return f"{name} ({g}g)"

    conversions = metadata.get("unit_conversions", {})
    lower_name = name.lower()
    category = _resolve_category(conversions.get("category", ""), lower_name)

    # Meat is always written by weight, even if unit_conversions is missing or wrong.
    if category == "meat":
        return _format_weight(grams, name) or _grams_fallback()

    if not conversions:
        return _grams_fallback()

    # No real signal from LLM tagging, or numbers identical to a cluster of unrelated
    # foods (see _KNOWN_PLACEHOLDER_SIGNATURES): be honest about the weight.
    if category == "wrapper":
        return _grams_fallback()
    if _is_known_placeholder(category, conversions):
        print(f"--- UNIT FORMAT: '{name}' matches a known placeholder cluster ({category}) — showing grams ---")
        return _grams_fallback()

    # 1. Weight-based: meat, tofu, dry pasta
    if category in ("meat", "noodle"):
        return _format_weight(grams, name) or _grams_fallback()

    # 2. Volume-based: tsp -> tbsp -> cups, never bottles/packages
    if category in VOLUME_CATEGORIES and conversions.get("cup"):
        return _format_volume(grams, conversions["cup"], name, category) or _grams_fallback()

    # 3. Whole-piece items — count only, never fractional
    piece_categories = ["produce_small", "piece", "produce_medium", "produce_large"]
    if category in piece_categories and conversions.get("piece"):
        count = round(grams / conversions["piece"])
        if count > 0:
            return f"{count} {name}"
        for unit in ("can", "package", "box", "container"):
            if conversions.get(unit):
                amount = grams / conversions[unit]
                lo, hi = _UNIT_SANITY_RANGE.get(unit, (0.5, 4))
                if lo <= amount <= hi:
                    formatted = _format_fractional_amount(amount, unit, f"{unit}s", name)
                    if formatted:
                        return formatted
        return _grams_fallback()

    # 4. Everything else (grain, etc.): category-preferred unit within a believable range
    allowed_units = [u for u in CATEGORY_UNIT_PREFERENCE.get(category, ["cup", "package"]) if u != "piece"]
    for unit in allowed_units:
        if not conversions.get(unit):
            continue
        amount = grams / conversions[unit]
        lo, hi = _UNIT_SANITY_RANGE.get(unit, (0.1, 6))
        if not (lo <= amount <= hi):
            continue
        if unit in lower_name:
            formatted = _format_fractional_amount(amount, "", "", name)
        else:
            formatted = _format_fractional_amount(amount, unit, f"{unit}s", name)
        if formatted:
            return formatted

    return _grams_fallback()

_COUNT_TICKS = [(0, "0"), (1, "1")]  # eggs, cloves, etc. stay whole numbers
_MEASURE_UNIT_RE = re.compile(
    r"^(\(|c|tsp|teaspoons?|tbsp|tablespoons?|cups?|pints?|pt|quarts?|qt|gal|gallons?|"
    r"oz|ounces?|lbs?|pounds?|g|kg|ml|l|"
    r"cans?|packages?|pkg|boxe?s?|containers?|bottles?|jars?|"
    r"sticks?|pinch(?:es)?|dash(?:es)?|bunch(?:es)?|sprigs?)\b", re.I)


def _ticks_for(rest: str):
    return _CULINARY_FRACTIONS if _MEASURE_UNIT_RE.match(rest.strip()) else _COUNT_TICKS


def _snap_value(cur_val: float, new_val: float, ticks, mode: str = "nearest") -> float:
    """Snaps new_val to a tick. mode: 'nearest' | 'down' | 'up'. Never snaps to 0.
    For measured units, a real change that rounds back to the current tick is
    pushed one tick in the direction of the change."""
    eps = 1e-6
    lo = int(min(cur_val, new_val)) - 1
    hi = int(max(cur_val, new_val)) + 1
    cands = sorted({w + f for w in range(lo, hi + 1) for f, _ in ticks if w + f > 0})
    if mode == "down":
        snapped = max([c for c in cands if c <= new_val + eps] or cands[:1])
    elif mode == "up":
        snapped = min([c for c in cands if c >= new_val - eps] or cands[-1:])
    else:
        snapped = min(cands, key=lambda c: abs(c - new_val))
    if ticks is _CULINARY_FRACTIONS:
        if new_val < cur_val - eps and snapped >= cur_val - eps:
            snapped = max([c for c in cands if c < cur_val - eps] or [cur_val])
        elif new_val > cur_val + eps and snapped <= cur_val + eps:
            snapped = min([c for c in cands if c > cur_val + eps] or [cur_val])
    return snapped


def _fmt_qty(value: float, ticks) -> str:
    whole = int(value + 1e-6)
    _, frac = min(ticks, key=lambda p: abs(p[0] - (value - whole)))
    if frac == "1":
        whole, frac = whole + 1, "0"
    if frac == "0":
        return f"{whole}"
    return f"{whole} {frac}" if whole else frac


def _snap_weight_to_fraction(ing: dict, target_weight: float, mode: str = "nearest"):
    """Returns (weight_grams, display_string_or_None) where the weight corresponds
    exactly to a fraction of the ingredient's ORIGINAL displayed unit."""
    exact = round(target_weight, 1)
    base_display = ing.get("base_display_string") or ing.get("display_string")
    base_weight = ing.get("base_weight_grams") or ing.get("weight_grams")
    if not base_display or not base_weight:
        return exact, None
    m = re.match(r"^([\d\s\/\.]+)\s+(.*)", base_display.strip())
    if not m:
        return exact, None
    try:
        base_val = float(sum(fractions.Fraction(s) for s in m.group(1).split()))
    except (ValueError, ZeroDivisionError):
        return exact, None
    if base_val <= 0:
        return exact, None
    rest = m.group(2)
    ticks = _CULINARY_FRACTIONS if (base_val % 1) else _ticks_for(rest)
    cur_val = base_val * ing["weight_grams"] / base_weight
    new_val = base_val * target_weight / base_weight
    snapped = _snap_value(cur_val, new_val, ticks, mode)
    return round(base_weight * snapped / base_val, 1), f"{_fmt_qty(snapped, ticks)} {rest}"


def _macro_overshoot(per_serving: dict, state) -> float:
    """0.0 when every active target is met; otherwise the summed relative miss.
    Calories/carbs/fat are ceilings, protein is a floor (matches validate_recipe_node)."""
    miss = 0.0
    for key, target, is_ceiling in (
        ("Calories (kcal)", state.get("target_calories"), True),
        ("Protein (g)", state.get("target_protein"), False),
        ("Carbohydrates (g)", state.get("target_carbs"), True),
        ("Fat (g)", state.get("target_fat"), True),
    ):
        if not target:
            continue
        cur = per_serving.get(key, 0)
        miss += max(0.0, (cur - target) / target) if is_ceiling else max(0.0, (target - cur) / target)
    return miss

def _macro_tag(meta: dict) -> str:
    def g(k):
        try:
            return round(float((meta or {}).get(k) or 0))
        except (TypeError, ValueError):
            return 0
    return (f"[per 100g: {g('Calories (kcal)')} kcal, P {g('Protein (g)')}g, "
            f"C {g('Carbohydrates (g)')}g, F {g('Fat (g)')}g]")


def _macro_gap_str(state, nutri: dict) -> str:
    """How far each active target is from the current recipe (per serving). 'N/A' when no target is set."""
    lines = []
    for label, key, tkey, ceiling, unit in (
        ("Calories", "Calories (kcal)", "target_calories", True, "kcal"),
        ("Protein", "Protein (g)", "target_protein", False, "g"),
        ("Carbs", "Carbohydrates (g)", "target_carbs", True, "g"),
        ("Fat", "Fat (g)", "target_fat", True, "g"),
    ):
        target = state.get(tkey)
        if not target:
            continue
        cur = nutri.get(key, 0) or 0
        gap = (cur - target) if ceiling else (target - cur)
        if gap > 0:
            lines.append(f"{label}: now {round(cur)}{unit}, target {'<=' if ceiling else '>='}{target}{unit}, "
                         f"need to {'cut' if ceiling else 'add'} about {round(gap)}{unit}")
        else:
            lines.append(f"{label}: now {round(cur)}{unit}, already meets target, do not worsen it")
    return "; ".join(lines) or "N/A"

def format_macro_nutrition(nutri: dict) -> str:
    lines = []
    for key in DISPLAY_MACRO_KEYS:
        if key in nutri:
            val = nutri[key]
            val = round(val, 2) if isinstance(val, (int, float)) else val
            lines.append(f"- {key}: {val}")
    return "\n".join(lines)

def _dedup_candidate_mods(mods):
    by_query = {}
    order = []
    for mod in mods:
        key = (mod.new_ingredient_query or "").strip().lower()
        if not key:
            order.append(mod)
            continue
        existing = by_query.get(key)
        if existing is None:
            by_query[key] = mod
            order.append(mod)
        elif existing.action != "substitute" and mod.action == "substitute":
            order[order.index(existing)] = mod
            by_query[key] = mod
    return order

def _dedup_same_query_adds(options: list):
    for strat in options:
        substitute_queries = {
            (m.new_ingredient_query or "").strip().lower()
            for m in strat.modifications
            if m.action == "substitute" and (m.new_ingredient_query or "").strip()
        }
        by_query = {}
        keep = []
        for m in strat.modifications:
            if m.action != "add" or not (m.new_ingredient_query or "").strip():
                keep.append(m)
                continue
            key = m.new_ingredient_query.strip().lower()
            if key in substitute_queries:
                print(f"--- SAME-ADD GUARD: '{strat.label}' dropping add '{key}' (already a substitute) ---")
                continue
            existing = by_query.get(key)
            if existing is None:
                by_query[key] = m
                keep.append(m)
            else:
                print(f"--- SAME-ADD GUARD: '{strat.label}' dropping duplicate add '{key}' ---")
                if (m.estimated_grams or 0) > (existing.estimated_grams or 0):
                    existing.estimated_grams = m.estimated_grams
        strat.modifications = keep

def _dedup_same_display(options: list) -> list:
    """Options that make the same edit to the same ingredient with the same everyday
    replacement name ('Beef' x3, different cuts) are one choice, not three."""
    seen, keep = set(), []
    for s in options:
        sig = frozenset(
            (m.action, m.old_ingredient_index,
             (m.new_ingredient_display or m.new_ingredient_query or "").strip().lower())
            for m in s.modifications
        )
        if sig in seen:
            print(f"--- DISPLAY DEDUP: dropping '{s.label}' (same swap, different cut) ---")
            continue
        seen.add(sig)
        keep.append(s)
    return keep

def _key_lemmas(text: str) -> set[str]:
    """Extract lemmatized, lowercased content nouns from an ingredient string, so
    'onion' matches 'onions' and 'tomato' matches 'tomatoes' regardless of which
    inflected form actually appears in a step."""
    doc = nlp(text.lower(), disable=["parser", "ner"])
    return {
        tok.lemma_ for tok in doc
        if tok.pos_ in ("NOUN", "PROPN") and tok.is_alpha
        and tok.lemma_ not in GENERIC_INGREDIENT_WORDS
        and len(tok.lemma_) > 2
    }

def _identity_lemmas(text: str) -> set[str]:
    """Broader than _key_lemmas — includes adjectives so near-duplicate ingredient
    names like 'sugar' vs 'brown sugar' don't collapse to the same set. Used ONLY
    to decide whether a removed ingredient is genuinely still present elsewhere,
    never for step-word matching."""
    doc = nlp(text.lower(), disable=["parser", "ner"])
    return {
        tok.lemma_ for tok in doc
        if tok.pos_ in ("NOUN", "PROPN", "ADJ") and tok.is_alpha
        and tok.lemma_ not in GENERIC_INGREDIENT_WORDS
        and len(tok.lemma_) > 2
    }

def _find_stale_references(steps: list[str], removed_raw_phrases: list[str], current_names: list[str]) -> list[str]:
    current_identity_sets = [_identity_lemmas(name or "") for name in current_names]

    step_docs = list(nlp.pipe([s.lower() for s in steps], disable=["parser", "ner"]))

    issues = []
    for phrase in removed_raw_phrases or []:
        if not phrase:
            continue
        # Only treat the removed ingredient as "still present elsewhere" if some
        # current ingredient's full descriptive lemma set (nouns+adjectives) is an
        # EXACT match — a shared head noun (sugar vs. brown sugar) is not enough.
        phrase_identity = _identity_lemmas(phrase)
        if phrase_identity and any(phrase_identity == ing_set for ing_set in current_identity_sets):
            continue
        phrase_lemmas = _key_lemmas(phrase)
        if not phrase_lemmas:
            continue
        for i, doc in enumerate(step_docs):
            step_lemmas = {tok.lemma_ for tok in doc if tok.is_alpha}
            for word in phrase_lemmas & step_lemmas:
                issues.append(f'Step {i+1} still says "{word}" — but it was removed ({phrase}).')
    return issues

def _patch_stale_steps(
    steps: list[str],
    removed_raw_phrases: list[str],
    substitution_map: dict,
) -> list[str]:
    """Deterministically fix steps that still reference a removed/replaced ingredient,
    matching via lemma (so plurals/inflections are caught) but substituting the exact
    surface form that appears in the step."""
    patched = list(steps)

        # 1. Direct substitutions — swap the exact old phrase only (no lemma guessing)
    for entry in (substitution_map or {}).values():
        old_core = strip_quantity((entry.get("old") or "").split(",")[0]).lower().strip()
        new_raw = re.sub(r"\s*\(\s*\d+(?:\.\d+)?\s*g\s*\)\s*$", "", (entry.get("new") or "").strip())
        new_core = strip_quantity(new_raw).lower().strip()
        if not old_core or not new_core or old_core == new_core:
            continue
        tokens = [re.escape(t) for t in re.split(r"[\s-]+", old_core) if t]
        if not tokens:
            continue
        pat = re.compile(r"\b" + r"[\s-]+".join(tokens) + r"\b", re.IGNORECASE)
        patched = [s if new_core in s.lower() else pat.sub(new_core, s) for s in patched]

    # 2. Plain removals — strip the clause around whatever surface form matched
    for phrase in removed_raw_phrases or []:
        if not phrase:
            continue
        phrase_lemmas = _key_lemmas(phrase)
        if not phrase_lemmas:
            continue
        new_patched = []
        for step in patched:
            # IMPORTANT: Remove disable=["parser"] so spaCy can read grammar syntax
            doc = nlp(step, disable=["ner"]) 
            
            # Keep the token objects themselves, not just the text
            hit_tokens = [tok for tok in doc if tok.is_alpha and tok.lemma_ in phrase_lemmas]
            
            if hit_tokens:
                cleaned = step
                for tok in hit_tokens:
                    # 1. Grab the noun and any adjectives/compounds mathematically attached to it
                    attached_nodes = [t for t in tok.children if t.dep_ in ("amod", "compound", "nummod")] + [tok]
                    
                    # 2. Find the exact character span of this grammatical cluster
                    start_char = min([t.idx for t in attached_nodes])
                    end_char = max([t.idx + len(t.text) for t in attached_nodes])
                    exact_phrase = step[start_char:end_char]
                    
                    # 3. Remove ONLY the matched phrase (plus the "and"/"or" joining it), not the rest of the clause
                    D = r"(?:(?:the|a|an|your|some|of)\s+)*"
                    P = re.escape(exact_phrase)
                    clause_pattern = re.compile(
                        rf"\s*,?\s*(?:and|or|plus)\s+{D}\b{P}\b|\s*{D}\b{P}\b(?:\s+(?:and|or)\b)?",
                        re.IGNORECASE,
                    )
                    cleaned = clause_pattern.sub("", cleaned)

                    # A verb or preposition can be left stranded before punctuation ("add,", "with.", "the,")
                    DANGLING_CONNECTOR_RE = re.compile(
                        r"\b(?:add|stir in|mix in|pour in|toss with|sprinkle with|top with|season with|"
                        r"a|an|the|your|my|our|their|his|her|its|some|of|with|in|into|from|to|for|by|on|at)"
                        r"\s*([.,!?])",
                        re.IGNORECASE,
                    )
                    cleaned = DANGLING_CONNECTOR_RE.sub(r"\1", cleaned)
                    cleaned = re.sub(r"\s*,(?:\s*,)+", ",", cleaned)   # ", ," -> ","
                    cleaned = re.sub(r"\s+([.,!?])", r"\1", cleaned)   # "word ." -> "word."
                    cleaned = re.sub(r"^[\s,;]+", "", cleaned)         # leading comma
                    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

                # Step only existed for the removed ingredient (nothing left but punctuation): drop it
                if len(re.findall(r"[A-Za-z]+", cleaned)) >= 2:
                    new_patched.append(cleaned)
            else:
                new_patched.append(step)
        patched = new_patched or patched

    return patched


_AMBIGUOUS_LEMMAS = {"it", "its", "they", "them", "their", "this", "that", "these", "those"}

def _step_has_standalone_reference(step_text: str) -> bool:
    """Uses spaCy POS tagging to flag a pronoun-like reference (it/them/this/etc.) used
    standalone ('add this', 'stir it in') rather than as a determiner in front of a noun
    ('this mixture', 'these cubes') — the tagger already resolves that distinction."""
    doc = nlp(step_text, disable=["parser", "ner"])  # POS tagging only, keep it cheap
    return any(tok.lower_ in _AMBIGUOUS_LEMMAS and tok.pos_ == "PRON" for tok in doc)

def _find_ambiguous_pronoun_steps(
    rewritten_steps: list[str],
    original_steps: list[str],
    substitution_map: dict,
    removed_raw_phrases: list[str],
) -> list[dict]:
    """Index-aligned check: if the ORIGINAL step at position i named an ingredient that
    was changed, and the REWRITTEN step at position i now refers to it only with a
    pronoun, that pronoun is ambiguous. Returns [{index, resolved_name}, ...]."""
    if len(rewritten_steps) != len(original_steps):
        return []  # step count changed (merged/split) — alignment unreliable, skip

    changed_terms = []
    for entry in (substitution_map or {}).values():
        old_name = (entry.get("old") or "").strip()
        new_name = (entry.get("new") or "").strip()
        core = re.sub(r"[\d/.\-]+", "", old_name).split(",")[0].strip().lower()
        if core and new_name:
            changed_terms.append((core, new_name))
    for phrase in removed_raw_phrases or []:
        core = re.sub(r"[\d/.\-]+", "", phrase or "").split(",")[0].strip().lower()
        if core:
            changed_terms.append((core, None))

    flagged = []
    for i, (orig_step, new_step) in enumerate(zip(original_steps, rewritten_steps)):
        orig_lower = orig_step.lower()
        new_lower = new_step.lower()

        mentioned_term = next(
            ((core, resolved) for core, resolved in changed_terms
             if re.search(rf"\b{re.escape(core)}\b", orig_lower)),
            None,
        )
        if not mentioned_term:
            continue
        core, resolved_name = mentioned_term

        if resolved_name and re.search(rf"\b{re.escape(resolved_name.split(',')[0].strip())}\b", new_lower):
            continue

        has_pronoun = _step_has_standalone_reference(new_step)
        if has_pronoun and resolved_name:
            flagged.append({"index": i, "resolved_name": resolved_name})

    return flagged


def _fix_ambiguous_steps(
    steps: list[str],
    flagged: list[dict],
) -> list[str]:
    """One small batched LLM call, fixing ONLY the pronoun in each flagged step —
    not regenerating the sentence."""
    if not flagged:
        return steps

    fix_chain = ambiguous_step_fix_prompt | small_llm.with_structured_output(
        AmbiguousStepFix, method="json_schema", strict=True
    )
    batch_inputs = [
        {
            "step_text": steps[item["index"]],
            "resolved_name": item["resolved_name"],
        }
        for item in flagged
    ]

    try:
        results = fix_chain.batch(batch_inputs)
    except Exception as e:
        print(f"--- AMBIGUOUS STEP FIX ERROR (leaving steps as-is): {e} ---")
        return steps

    patched = list(steps)
    for item, result in zip(flagged, results):
        patched[item["index"]] = result.fixed_step
    return patched


def _augment_strategies_with_missed_violators(options: list, ctx: dict) -> set:
    current_ingredients = ctx["current_ingredients"]
    violator_indices = ctx["violator_indices"]
    safety_net_keys = set()
    if not violator_indices:
        return safety_net_keys

    candidate_substitute_names = _known_substitute_candidates(ctx["requested_diets"])
    candidate_lower_set = {c.lower() for c in candidate_substitute_names}
    violator_display_names = {}
    for v_idx in violator_indices:
        ing = current_ingredients[v_idx]
        violator_display_names[v_idx] = (
            ing.get("display_string")
            or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
        )

    def _find_missed(strat) -> set:
        addressed = {
            m.old_ingredient_index for m in strat.modifications
            if m.action in ("remove", "substitute") and m.old_ingredient_index is not None
        }
        for m in strat.modifications:
            if m.action not in ("remove", "substitute") or not m.ingredient_name:
                continue
            target = m.ingredient_name.lower()
            for v_idx in violator_indices:
                v_ing = current_ingredients[v_idx]
                v_name = (v_ing.get("natural_name") or v_ing.get("name") or "").lower()
                if v_name and re.search(rf"\b{re.escape(v_name)}\b", target):
                    addressed.add(v_idx)
        return set(violator_indices) - addressed

    missed_by_strategy = {i: _find_missed(strat) for i, strat in enumerate(options)}

    # --- Deterministic enforcement: every missed violator gets a substitute ---
    # Embeddings only run if some strategy actually missed a violator.
    needed_indices = sorted({v for missed in missed_by_strategy.values() for v in missed})
    ranked_matches = {}
    if needed_indices:
        ranked_matches = dict(zip(
            needed_indices,
            _ranked_known_substitutes(
                [violator_display_names[v_idx] for v_idx in needed_indices],
                candidate_substitute_names,
            ),
        ))

    for i, strat in enumerate(options):
        still_missed = missed_by_strategy.get(i) or set()
        if not still_missed:
            continue
        genuine_keys = {
            m.new_ingredient_query.strip().lower()
            for m in strat.modifications if m.new_ingredient_query
        }
        claimed_substitutes = {k for k in genuine_keys if k in candidate_lower_set}

        for v_idx in sorted(still_missed):
            print(f"--- VIOLATOR SAFETY NET: '{strat.label}' missing idx={v_idx} — adding deterministic fallback ---")
            ing = current_ingredients[v_idx]
            display_name = ing.get("display_string") or ing.get("natural_name") or ing.get("name") or ""

            known_match = next(
                (c for c in ranked_matches.get(v_idx, []) if c.lower() not in claimed_substitutes),
                None,
            )
            if known_match:
                print(f"--- SAFETY NET: '{violator_display_names[v_idx]}' -> trying known substitute '{known_match}' first ---")
                new_query = known_match
                claimed_substitutes.add(known_match.lower())
            else:
                query_name = _shorten_for_prompt(
                    ing.get("natural_name") or ing.get("name") or strip_quantity(display_name)
                )
                new_query = f"alternative to {query_name}"

            strat.modifications.append(SingleModification(
                action="substitute",
                old_ingredient_index=v_idx,
                ingredient_name=display_name,
                new_ingredient_query=new_query,
                estimated_grams=ing.get("weight_grams", 0),
            ))
            key = new_query.lower()
            if key not in genuine_keys:
                safety_net_keys.add((strat.label, key))

    return safety_net_keys

def _dedup_same_index_mods(options: list):
    """A strategy with two remove/substitute mods on the SAME old_ingredient_index
    is never valid — deterministically keep one (prefer 'substitute' over
    'remove'/'reduce', since it's the more complete fix) instead of relying on
    the coherence LLM to catch (or correctly diagnose) this by eye."""
    action_priority = {"substitute": 0, "remove": 1, "reduce": 2}
    for strat in options:
        by_index = {}
        keep = []
        for m in strat.modifications:
            if m.old_ingredient_index is None or m.action not in action_priority:
                keep.append(m)
                continue
            existing = by_index.get(m.old_ingredient_index)
            if existing is None:
                by_index[m.old_ingredient_index] = m
            elif action_priority[m.action] < action_priority[existing.action]:
                print(f"--- SAME-INDEX GUARD: '{strat.label}' idx={m.old_ingredient_index} — keeping '{m.action}', dropping '{existing.action}' ---")
                by_index[m.old_ingredient_index] = m
            else:
                print(f"--- SAME-INDEX GUARD: '{strat.label}' idx={m.old_ingredient_index} — dropping redundant '{m.action}' ---")
        strat.modifications = keep + list(by_index.values())

def _norm_ing(text: str) -> str:
    """'1 (16 ounce) package farfalle pasta' -> 'farfalle pasta'"""
    t = (text or "").lower()
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"\b\d+(?:[./]\d+)?\b", " ", t)
    t = re.sub(rf"\b(?:{_UNIT_WORDS})\b", " ", t)
    t = re.sub(r"[^a-z ]", " ", t)
    return " ".join(t.split())

def _ing_display(ing: dict) -> str:
    return ing.get("display_string") or ing.get("natural_name") or ing.get("name") or ""


def _sanitize_strategies(
    options: list,
    current_ingredients: list,
    detected_intent: str = "",
    allowed_indices: Optional[set] = None,
    enforce_scope: bool = False,
):
    """
    - Drop no-op substitutions (X -> X).
    - On pure REDUCTION requests: drop every 'add', and drop any edit that
      touches an ingredient other than the target(s) / mandatory indices.
    - Drop strategies left with no modifications.
    allowed_indices: indices the user targeted + violators + allergy matches.
    If empty/None, the index restriction is skipped (target unknown).
    """
    reduction_only = str(detected_intent or "").upper().startswith("REDUCTION")
    substitution_only = str(detected_intent or "").upper().startswith("SUBSTITUTION")
    cleaned = []
    for strat in options:
        keep = []
        for m in strat.modifications:
            idx = m.old_ingredient_index
            if m.action == "substitute" and not (m.new_ingredient_query or "").strip():
                m.action = "remove"
                m.new_ingredient_query = None
                m.new_ingredient_display = None
            # no-op substitute (farfalle -> farfalle)
            if (
                m.action == "substitute"
                and m.new_ingredient_query
                and idx is not None
                and 0 <= idx < len(current_ingredients)
                and _norm_ing(m.new_ingredient_query) == _norm_ing(_ing_display(current_ingredients[idx]))
            ):
                print(f"--- SANITIZE: '{strat.label}' dropping no-op substitute idx={idx} ---")
                continue

            if reduction_only and m.action == "add":
                print(f"--- SANITIZE: '{strat.label}' dropping unrequested add '{m.new_ingredient_query}' ---")
                continue
            if (reduction_only or enforce_scope) and allowed_indices and idx is not None and idx not in allowed_indices:
                print(f"--- SANITIZE: '{strat.label}' dropping out-of-scope {m.action} on idx={idx} ---")
                continue

            keep.append(m)

        if substitution_only and not any(m.action in ("substitute", "add") for m in keep):
            print(f"--- SANITIZE: dropping '{strat.label}' (swap requested, option has no swap) ---")
            continue

        if not keep:
            print(f"--- SANITIZE: dropping strategy '{strat.label}' (no modifications left) ---")
            continue
        strat.modifications = keep
        cleaned.append(strat)
    return cleaned

def _drop_out_of_scope_edits(options: list, allowed_indices: set) -> list:
    """Diet/allergy requests: extra edits on non-violators are kept only when
    they make an option genuinely different. If an option's in-scope edits
    (same ingredient -> same replacement) match an earlier option's, its
    extras are dropped so it collapses in dedup instead of posing as a
    distinct choice."""
    if not allowed_indices:
        return options

    def _in_scope(m) -> bool:
        idx = m.old_ingredient_index
        return idx is None or idx in allowed_indices

    def _sig(strat):
        return frozenset(
            (m.old_ingredient_index, (m.new_ingredient_query or "").strip().lower())
            for m in strat.modifications
            if m.old_ingredient_index in allowed_indices
        )

    seen = set()
    kept = []
    for strat in options:
        sig = _sig(strat)
        if not sig and not any(m.old_ingredient_index is None for m in strat.modifications):
            print(f"--- SCOPE GUARD: dropping '{strat.label}' (only touches non-violators) ---")
            continue
        if sig in seen:
            keep = [m for m in strat.modifications if _in_scope(m)]
            if len(keep) != len(strat.modifications):
                print(f"--- SCOPE GUARD: '{strat.label}' extras were the only difference, dropping them ---")
                strat.modifications = keep
                strat.rationale = "Replace the ingredients that don't fit the request"
        seen.add(sig)
        kept.append(strat)
    return kept

def _relabel_strategies(options: list, current_ingredients: list):
    """Build labels from the actual modifications, so the label can never
    disagree with what the option does. Labels are kept unique."""
    used = {}
    for strat in options:
        parts = []
        for m in strat.modifications:
            idx = m.old_ingredient_index
            old = ""
            if idx is not None and 0 <= idx < len(current_ingredients):
                ing = current_ingredients[idx]
                old = _norm_ing(
                    (ing.get("natural_name") or ing.get("name") or _ing_display(ing)).split(",")[0]
                )
            new = _norm_ing(m.new_ingredient_display or (m.new_ingredient_query or "").split(",")[0])
            if m.action == "reduce":
                parts.append(f"Reduce {old}")
            elif m.action == "remove":
                parts.append(f"Remove {old}")
            elif m.action == "substitute":
                parts.append(f"Swap {old} for {new}")
            elif m.action == "add":
                parts.append(f"Add {new}")
        label = ", ".join(p for p in parts if p.strip()).strip() or strat.label
        label = label[:1].upper() + label[1:]
        n = used.get(label, 0) + 1
        used[label] = n
        strat.label = label if n == 1 else f"{label} ({n})"

def _search_all_option_ingredients(
    strategies_result,
    current_ingredients: list,
    requested_diets: Optional[List[str]],
    recipe_name: str = "N/A",
    rejected_by_query: Optional[dict] = None,
    safety_net_keys: Optional[set] = None,
    macro_gap: str = "N/A",
):
    """Batch-search every new_ingredient_query, then run the SAME strict selector
    used at apply-time so 'availability' reflects true selectability, not just
    nonzero search hits. Returns:
      - cache: {query.lower(): raw results} — reused by apply_modification_node
      - availability_by_label: human-readable findings fed to coherence check
      - selection_cache: {query.lower(): resolved best_index or None} — reused
        by apply_modification_node so it doesn't re-judge with a stricter prompt
    """
    safety_net_keys = safety_net_keys or set()
    rejected_by_query = rejected_by_query or {}
    show_macros = bool(macro_gap) and macro_gap != "N/A"
    grams_by_key = {}
    replaces_by_key = {}
    seen_queries = {}
    for strat in strategies_result.options:
        for mod in strat.modifications:
            if mod.action not in ("add", "substitute") or not mod.new_ingredient_query:
                continue
            key = mod.new_ingredient_query.lower()
            if key in seen_queries:
                continue
            if (mod.action == "substitute" and mod.old_ingredient_index is not None
                    and 0 <= mod.old_ingredient_index < len(current_ingredients)):
                ing_old = current_ingredients[mod.old_ingredient_index]
                replaces_by_key[key] = _ing_display(ing_old) + (
                    f" ({ing_old.get('weight_grams')}g per serving) {_macro_tag(ing_old.get('base_metadata'))}"
                    if show_macros else ""
                )
            exclude_ids = list(rejected_by_query.get(key, []))
            if mod.action == "substitute" and mod.old_ingredient_index is not None:
                if 0 <= mod.old_ingredient_index < len(current_ingredients):
                    old_id = current_ingredients[mod.old_ingredient_index].get("base_metadata", {}).get("ID")
                    if old_id is not None:
                        exclude_ids.append(old_id)
            seen_queries[key] = (mod.new_ingredient_query, exclude_ids or None)

    cache = {}
    selection_cache = {}
    if seen_queries:
        queries = [q for q, _ in seen_queries.values()]
        exclude_ids = [eid for _, eid in seen_queries.values()]
        print(f"--- PROPOSE-TIME SEARCH: {len(queries)} unique ingredient queries across all options ---")
        results = search_ingredient_hybrid_batch.invoke({
            "queries": queries, "diets": requested_diets, "k": 7, "exclude_ids": exclude_ids,
        })
        for key, res in zip(seen_queries.keys(), results):
            cache[key] = res

        # Run the SAME strict selection used in apply_modification_node, now,
        # so a bad-but-nonempty match can't sail through coherence.
        pending = [(key, res) for key, res in cache.items() if res]
        if pending:
            batched_queries_str = "\n\n".join([
                f"QUERY {i}: \"{key}\"\n"
                + (f"REPLACES (original recipe ingredient): {replaces_by_key[key]}\n" if key in replaces_by_key else "")
                + "Options:\n" + "\n".join(
                    f"[{idx}] {r['metadata'].get('NaturalName', r['name'])}"
                    f"{(' ' + _macro_tag(r['metadata'])) if show_macros else ''}"
                    for idx, r in enumerate(res)
                )
                for i, (key, res) in enumerate(pending)
            ])
            batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
                BatchIngredientSelection, method="json_schema", strict=True
            )
            try:
                batch_result = batch_chain.invoke({
                    "recipe_name": recipe_name,
                    "requested_diet": ", ".join(requested_diets or []) or "None",
                    "batched_queries_str": batched_queries_str,
                    "num_queries": len(pending),
                    "max_query_index": len(pending) - 1,
                    "macro_gap": macro_gap,
                })
                sel_by_idx = {s.query_index: s for s in batch_result.selections}
                for i, (key, res) in enumerate(pending):
                    sel = sel_by_idx.get(i)
                    if sel is not None and 0 <= sel.best_index < len(res):
                        selection_cache[key] = sel.best_index
                        if show_macros and sel.estimated_grams and sel.estimated_grams > 0:
                            grams_by_key[key] = float(sel.estimated_grams)
                    else:
                        selection_cache[key] = None
            except Exception as e:
                print(f"--- PROPOSE-TIME SELECTION ERROR (fail-open): {e} ---")
                for key, res in pending:
                    selection_cache[key] = None
    if grams_by_key:
        for strat in strategies_result.options:
            for mod in strat.modifications:
                if mod.action != "add" or not mod.new_ingredient_query:
                    continue
                key = mod.new_ingredient_query.lower()
                g = grams_by_key.get(key)
                res = cache.get(key) or []
                sel = selection_cache.get(key)
                if not g or not (res and sel is not None and 0 <= sel < len(res)):
                    continue
                meta = res[sel].get("metadata") or {}
                cat = _resolve_category(
                    (meta.get("unit_conversions") or {}).get("category", ""),
                    (meta.get("NaturalName") or res[sel]["name"]).lower(),
                )
                if cat in {"spice", "herb", "powder"}:
                    continue  # seasonings keep the planner's amount
                base = float(mod.estimated_grams or 0)
                if base > 0:
                    g = min(max(g, base * 0.5), base * 3)
                mod.estimated_grams = round(min(g, 200.0), 1)

    for key in seen_queries:
        res = cache.get(key) or []
        sel = selection_cache.get(key)
        picked = res[sel]["name"] if (res and sel is not None and 0 <= sel < len(res)) else None
        print(f"--- QUERY RESOLUTION: '{key}' hits={len(res)} picked={picked} top3={[r['name'] for r in res[:3]]} ---")

    total_g = sum(float(i.get("weight_grams") or 0) for i in current_ingredients) or 1.0
    changed = False
    for strat in strategies_result.options:
        kept = []
        for mod in strat.modifications:
            if mod.action not in ("add", "substitute") or not mod.new_ingredient_query:
                kept.append(mod)
                continue
            key = mod.new_ingredient_query.lower()
            res = cache.get(key) or []
            sel = selection_cache.get(key)
            if res and sel is not None and 0 <= sel < len(res):
                kept.append(mod)
                continue
            if mod.action == "add":
                changed = True          # drop an unresolved add
                continue
            idx = mod.old_ingredient_index
            share = 0.0
            if idx is not None and 0 <= idx < len(current_ingredients):
                share = float(current_ingredients[idx].get("weight_grams") or 0) / total_g
            if share <= 0.20:           # small ingredient: removing it is an acceptable fallback
                mod.action = "remove"
                mod.new_ingredient_query = None
                mod.new_ingredient_display = None
                changed = True
            kept.append(mod)            # big ingredient: leave it, option still fails below
        strat.modifications = kept
    if changed:
        strategies_result.options = [s for s in strategies_result.options if s.modifications]
        _relabel_strategies(strategies_result.options, current_ingredients)

    availability_by_label = {}
    for strat in strategies_result.options:
        lines = []
        for mod in strat.modifications:
            if mod.action not in ("add", "substitute") or not mod.new_ingredient_query:
                continue
            key = mod.new_ingredient_query.lower()
            found = cache.get(key, [])
            sel_idx = selection_cache.get(key)
            if found and sel_idx is not None:
                lines.append(f'- "{mod.new_ingredient_query}" -> found: {found[sel_idx]["metadata"].get("NaturalName", found[sel_idx]["name"])}')
            elif (strat.label, key) in safety_net_keys:
                lines.append(f'- "{mod.new_ingredient_query}" -> NO MATCH FOUND in database (diet-violator safety-net substitute)')
            else:
                lines.append(f'- "{mod.new_ingredient_query}" -> NO MATCH FOUND in database')
        availability_by_label[strat.label] = "\n".join(lines) if lines else "(no new ingredients required for this option)"

    return cache, availability_by_label, selection_cache



def _dedup_strategy_options(options: list, ingredient_search_cache: dict):
    """Collapse strategies that make the identical underlying edit but were phrased
    differently by the LLM — either in wording (paraphrased query) or in mechanics
    (a plain 'substitute(idx, Y)' vs. a two-step 'remove/reduce(idx) + add(Y)' that
    lands on the same end state). Identity is resolved via the DB ingredient each
    option's new_ingredient_query actually matched. Returns (kept_options,
    dropped_as_duplicate), where dropped_as_duplicate is a list of (strategy, kept_label).
    """
    def _resolve_target(query: str):
        key = query.strip().lower()
        hits = ingredient_search_cache.get(key) or []
        resolved = hits[0]["metadata"].get("ID") if hits else None
        return f"id:{resolved}" if resolved is not None else f"q:{key}"

    def _edit_identity(mod) -> tuple:
        if mod.action in ("add", "substitute") and mod.new_ingredient_query:
            return (mod.action, mod.old_ingredient_index, _resolve_target(mod.new_ingredient_query))
        return (mod.action, mod.old_ingredient_index, None)

    def _signature(strat) -> frozenset:
        removes_reduces = [m for m in strat.modifications if m.action in ("remove", "reduce")]
        orphan_adds = [m for m in strat.modifications if m.action == "add" and m.new_ingredient_query]
        # A strategy that's ONLY "remove/reduce this one ingredient" + "add that one
        # ingredient" is end-state-identical to substitute(idx, target) — canonicalize
        # it to the same identity so it collapses against a plain substitute option.
        if len(strat.modifications) == 2 and len(removes_reduces) == 1 and len(orphan_adds) == 1:
            idx = removes_reduces[0].old_ingredient_index
            target = _resolve_target(orphan_adds[0].new_ingredient_query)
            return frozenset({("substitute", idx, target)})
        return frozenset(_edit_identity(m) for m in strat.modifications)

    seen = {}
    kept, dropped = [], []
    for strat in options:
        signature = _signature(strat)
        if signature in seen:
            print(f"--- DEDUP: dropping '{strat.label}' — same edit as '{seen[signature]}' ---")
            dropped.append((strat, seen[signature]))
            continue
        seen[signature] = strat.label
        kept.append(strat)
    return kept, dropped

def _candidates_display(candidates: list) -> str:
    if not candidates:
        return "(none)"
    lines = []
    for i, r in enumerate(candidates, start=1):
        name = r.get("RecipeName") or r.get("title") or "Untitled"
        rid = r.get("recipe_id", "")
        diets = r.get("dietary_restrictions") or []
        diet_str = f" | diets: {', '.join(diets)}" if diets else ""
        lines.append(f"{i}. {name} (recipe_id={rid}){diet_str}")
    return "\n".join(lines)


def _resolve_candidate(candidates: list, selected):
    """Resolve chat selection by 1-based index or fuzzy recipe name. Never auto-picks."""
    if not candidates or selected is None:
        return None
    raw = str(selected).strip()
    if not raw:
        return None

    # Ordinal: "1", "2", "mon 1", "#3"
    m = re.search(r"(?:^|[^\d])(\d{1,2})(?:[^\d]|$)", raw)
    if raw.isdigit() or (m and re.fullmatch(r"(?:m[oó]n\s*)?#?\d{1,2}", raw, flags=re.IGNORECASE)):
        idx = int(raw) if raw.isdigit() else int(m.group(1))
        if 1 <= idx <= len(candidates):
            return candidates[idx - 1]
        return None

    # Digits-only embedded like "món 2"
    if m and len(raw) <= 12:
        idx = int(m.group(1))
        if 1 <= idx <= len(candidates):
            return candidates[idx - 1]

    needle = raw.lower()

    # 1. Exact match — always unambiguous, safe to return immediately.
    for r in candidates:
        name_l = (r.get("RecipeName") or r.get("title") or "").strip().lower()
        if name_l and needle == name_l:
            return r

    # 2. Substring match — only trust it if it's unique across the candidate list.
    #    Similar-named dishes (e.g. "Chicken Alfredo" vs "Spicy Chicken Alfredo")
    #    can all contain the same substring; picking the first one silently
    #    would be a wrong bind, not a real selection.
    substring_matches = []
    for r in candidates:
        name_l = (r.get("RecipeName") or r.get("title") or "").strip().lower()
        if not name_l:
            continue
        if needle in name_l or name_l in needle:
            substring_matches.append(r)
    if len(substring_matches) == 1:
        return substring_matches[0]
    # len > 1 → ambiguous, fall through to fuzzy scoring below instead of guessing

    best = None
    best_score = 0.0
    for r in candidates:
        name_l = (r.get("RecipeName") or r.get("title") or "").strip().lower()
        if not name_l:
            continue
        score = SequenceMatcher(None, needle, name_l).ratio()
        if score > best_score:
            best_score = score
            best = r
    if best is not None and best_score >= 0.6:
        return best
    return None


def _criteria_notes(state: SystemState, recipes: list) -> str:
    """Honest diet-tag notes only (no fake nutrition until post-select)."""
    diets = state.get("diets") or []
    dietary = get_profile(state).dietary_restrictions
    notes = []
    if diets:
        notes.append(f"Requested diet filter(s): {', '.join(diets)}")
    if dietary:
        notes.append(f"Profile dietary restrictions: {', '.join(dietary)}")
    for t_name, t_val in (
        ("calories", state.get("target_calories")),
        ("protein", state.get("target_protein")),
        ("carbs", state.get("target_carbs")),
    ):
        if t_val:
            notes.append(
                f"Macro target ({t_name}={t_val}) cannot be verified until the user picks a dish "
                f"and nutrition is calculated — invite them to choose first, then adjust."
            )
            break

    if diets and recipes:
        positive_tags, negative_tags = split_diet_tags(diets)
        short = []
        for r in recipes:
            tags = r.get("dietary_restrictions") or []
            missing = [t for t in positive_tags if t not in tags]
            violating = [t for t in negative_tags if t in tags]
            if missing or violating:
                short.append(r.get("RecipeName") or "Untitled")
        if short:
            notes.append(
                f"These dishes may not already carry the '{', '.join(diets)}' tag(s) and may need edits after selection: "
                + ", ".join(short)
            )
        else:
            notes.append(f"All listed dishes carry the '{', '.join(diets)}' dietary tag(s) in metadata.")
    if not notes:
        return "No unmet criteria flagged from metadata; invite the user to pick a dish and say what to tweak."
    return "\n".join(notes)


def classify_turn_node(state: SystemState):
    print("--- NODE: CLASSIFYING TURN ---")
    phase = state.get("phase") or "gather"
    candidates = state.get("candidate_recipes") or []
    has_bound = bool((state.get("current_recipe") or {}).get("RecipeName")) or bool(
        state.get("current_recipe_ingredients")
    )

    latest_text = (state["messages"][-1].content or "").strip() if state.get("messages") else ""

    if phase == "await_modification_selection" and state.get("pending_modification_options"):
        try:
            resolved_option = _resolve_modification_choice(
                state["pending_modification_options"], latest_text
            )
        except Exception as e:
            print(f"--- MODIFICATION SELECTION RESOLVE ERROR: {e} ---")
            resolved_option = None
        if resolved_option is not None:
            return {
                "turn_action": "select_modification",
                "mode": "modify",
                "selected_name_or_index": latest_text,
                "ready_for_rag": True,
                "clarifying_question": None,
            }
        # Falls through below — if the user abandons the modification choice
        # (new_search, discuss, an unrelated request) instead of picking one,
        # the classifier below decides the new action, and the clear check
        # at the bottom of this function wipes the stale options.

    # A bare number ("2", "#2", "món 2") is always a pick from the list when a list
    # exists, even if a recipe is already bound (user choosing a different dish).
    raw = latest_text.strip()
    is_bare_ordinal = bool(
        re.fullmatch(r"(?:m[oó]n\s*)?#?\d{1,2}", raw, flags=re.IGNORECASE)
    )
    if (
        candidates
        and not state.get("pending_modification_options")
        and (
            is_bare_ordinal
            or (phase == "await_selection" and not has_bound and len(raw.split()) <= 10)
        )
    ):
        resolved_candidate = _resolve_candidate(candidates, raw)
        if resolved_candidate is not None:
            print(f"--- CLASSIFY SHORTCUT: resolved '{raw}' -> {resolved_candidate.get('RecipeName')} ---")
            return {
                "turn_action": "select_recipe",
                "mode": "detail",
                "selected_name_or_index": latest_text,
                "ready_for_rag": True,
                "clarifying_question": None,
            }

    try:
        human_only = _recent_humans(state, 1 if has_bound else 2)
        chain = turn_decision_prompt | turn_decision_llm
        result = chain.invoke({
            "phase": phase,
            "has_bound_recipe": str(has_bound),
            "bound_recipe_name": (state.get("current_recipe") or {}).get("RecipeName") or "None",
            "candidates_str": _candidates_display(candidates),
            "chat_history": human_only,
        })
    except Exception as e:
        print(f"--- CLASSIFY ERROR: turn decision failed ({e}) ---")
        traceback.print_exc()
        # Fail safe: treat as an ambiguous/gather turn rather than 500 the request.
        return {
            "turn_action": "gather_more",
            "ready_for_rag": False,
            "selected_name_or_index": None,
            "clarifying_question": None,
            "mode": "clarify",
        }

    print(f"--- RAW LLM DECISION: action={result.action} ready_for_rag={result.ready_for_rag} sel={result.selected_name_or_index} ---")

    action = result.action
    # Soft guards
    if action in ("select_recipe", "modify") and not candidates and not has_bound:
        if action == "modify" and result.selected_name_or_index:
            pass  # named dish + change, nothing searched/bound yet — let it through to search
        elif result.ready_for_rag:
            action = "run_basic_rag"
        else:
            action = "gather_more"
    if action == "gather_more" and result.ready_for_rag:
        action = "run_basic_rag"
    if action == "run_basic_rag" and not result.ready_for_rag:
        action = "gather_more"

    # A modify that names a dish which is neither the bound recipe nor a listed candidate
    # is really a request for a different dish -> fresh search, not a passthrough edit.
    if action == "modify" and has_bound and result.selected_name_or_index:
        sel = str(result.selected_name_or_index).strip()
        in_candidates = _resolve_candidate(candidates, sel) is not None
        is_bound = (
            not sel.isdigit()
            and _resolve_candidate([state.get("current_recipe")], sel) is not None
        )
        if not in_candidates and not is_bound:
            print(f"--- CLASSIFY GUARD: modify names unknown dish {sel!r} -> new_search ---")
            action = "new_search"
            result.ready_for_rag = True
            result.selected_name_or_index = None

    # Map to legacy mode for downstream nodes
    mode_map = {
        "gather_more": "clarify",
        "run_basic_rag": "suggest",
        "select_recipe": "detail",
        "modify": "modify",
        "discuss": "discuss",
        "new_search": "suggest" if result.ready_for_rag else "clarify",
    }
    mode = mode_map.get(action, "discuss")

    print(f"--- TURN ACTION: {action} | ready={result.ready_for_rag} | phase={phase} ---")

    # Bound modify must not carry a selection that re-binds the same candidate
    # (that would wipe current_recipe_ingredients / applied_modifications).
    selected = result.selected_name_or_index
    if action == "modify" and has_bound and selected:
        resolved = _resolve_candidate(candidates, selected)
        if resolved is not None and _same_recipe(resolved, state.get("current_recipe")):
            print(
                f"--- CLASSIFY GUARD: dropping selected_name_or_index={selected!r} "
                "(same as bound recipe; preserve working mods) ---"
            )
            selected = None
        elif resolved is not None:
            # A different candidate: only honor it if the user actually asked for that dish.
            text_l = latest_text.lower()
            cand_name = (resolved.get("RecipeName") or resolved.get("title") or "").strip().lower()
            m_ord = re.match(r"\s*#?(\d{1,2})\b", str(selected))
            named = bool(cand_name) and cand_name in text_l
            ordinal = bool(m_ord) and bool(
                re.search(rf"(?:#|\bno\.?\s*|\bnumber\s*|\boption\s*|\bmón\s*){m_ord.group(1)}\b", text_l)
            )
            if not (named or ordinal):
                print(
                    f"--- CLASSIFY GUARD: dropping selected_name_or_index={selected!r} "
                    "(different candidate, user did not ask for it) ---"
                )
                selected = None

    updates = {
        "turn_action": action,
        "ready_for_rag": result.ready_for_rag,
        "selected_name_or_index": selected,
        "clarifying_question": result.clarifying_question,
        "mode": mode,
    }

    if action == "new_search":
        updates.update({
            "candidate_recipes": [],
            "current_recipe": {},
            "current_recipe_ingredients": [],
            "total_nutrition": {},
            "applied_modifications": [],
            "removed_raw_phrases": [],
            "substitution_map": {},
            "phase": "gather",
            "retrieved_recipes": [],
        })
        if result.ready_for_rag:
            updates["turn_action"] = "run_basic_rag"
            updates["mode"] = "suggest"
            updates["phase"] = "suggest_candidates"

    if action != "select_modification" and state.get("pending_modification_options"):
        print("--- CLEARING STALE pending_modification_options: turn routed away from modification flow ---")
        updates["pending_modification_options"] = []

    return updates


def companion_response_node(state: SystemState):
    """gather_more / discuss / need-selection replies without RAG."""
    print("--- NODE: COMPANION RESPONSE ---")
    action = state.get("turn_action")
    candidates = state.get("candidate_recipes") or []
    clarifying = state.get("clarifying_question") or ""
    bound_name = (state.get("current_recipe") or {}).get("RecipeName")

    if action == "discuss":
        chat_history = _trim_history(state["messages"], 7)
        if bound_name:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{bound_name}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        response = (discuss_prompt | small_llm).invoke({
            "chat_history": chat_history,
        })
        return {"messages": [response], "phase": state.get("phase") or "gather"}

    # Ask which candidate when modify/select is ambiguous
    if candidates and not bound_name and (
        action == "modify"
        or (
            action in ("gather_more", "select_recipe")
            and (state.get("phase") or "") == "await_selection"
        )
    ):
        response = (need_selection_prompt | small_llm).invoke({
            "candidates_str": _candidates_display(candidates),
            "clarifying_question": clarifying or "Which dish did you mean? Say the name or the number.",
            "chat_history": _recent_humans(state, 1),
        })
        return {"messages": [response], "phase": "await_selection"}

    response = (gather_prompt | small_llm).invoke({
        "user_profile_str": format_profile_for_prompt(state),
        "clarifying_question": clarifying or "What would you like to cook?",
        "chat_history": _trim_history(state["messages"], 4),
    })
    return {"messages": [response], "phase": "gather"}

def reorder_candidates_node(state: SystemState):
    """Keep the reranked shortlist order. Does not ask an LLM to move a recipe."""
    print("--- NODE: REORDERING CANDIDATES ---")
    recipes = list(state.get("retrieved_recipes") or [])
    if not recipes:
        return {
            "candidate_recipes": [],
            "retrieved_recipes": [],
            "current_recipe": {},
            "current_recipe_ingredients": [],
            "phase": "await_selection",
        }

    notes = _criteria_notes(state, recipes)
    return {
        "retrieved_recipes": recipes,
        "candidate_recipes": recipes,
        "pending_criteria_notes": notes,
        "phase": "suggest_candidates",
        "current_recipe": {},
        "current_recipe_ingredients": [],
    }


def candidate_reply_node(state: SystemState):
    print("--- NODE: CANDIDATE REPLY ---")
    candidates = state.get("candidate_recipes") or state.get("retrieved_recipes") or []
    reply_language = reply_language_from_state(state)
    if not candidates:
        if is_vietnamese(reply_language):
            msg = (
                "🍽️ Mình đã tìm trong kho công thức nhưng chưa thấy món nào khớp tiêu chí đó. "
                "Bạn muốn thử tên món khác hoặc danh sách nguyên liệu khác không?"
            )
        else:
            msg = (
                "🍽️ I searched my pantry but couldn't find recipes that fit those criteria. "
                "Want to try a different dish name or ingredient list?"
            )
        return {
            "messages": [AIMessage(content=msg)],
            "phase": "gather",
            "mode": "clarify",
        }

    lines = []
    for i, r in enumerate(candidates, start=1):
        name = r.get("RecipeName") or r.get("title") or "Untitled"
        rid = r.get("recipe_id", "")
        lines.append(f"{i}. [{name}]({rid})")
    candidates_str = "\n".join(lines)

    response = (candidate_reply_prompt | small_llm).invoke({
        "criteria_notes": state.get("pending_criteria_notes") or "None",
        "candidates_str": candidates_str,
    })
    return {
        "messages": [response],
        "phase": "await_selection",
        "mode": "candidates",
    }


def bind_selected_recipe_node(state: SystemState):
    """Bind a candidate chosen by chat name/ordinal. Does not auto-pick."""
    print("--- NODE: BIND SELECTED RECIPE ---")
    candidates = state.get("candidate_recipes") or []
    bound = state.get("current_recipe") or {}
    selected = _resolve_candidate(candidates, state.get("selected_name_or_index"))

    # modify with already-bound recipe and no new selection
    if (
        selected is None
        and state.get("turn_action") == "modify"
        and bound.get("RecipeName")
    ):
        print("--- BIND: modify passthrough — preserving working ingredients ---")
        return {
            "retrieved_recipes": [bound],
            "mode": "modify",
            "phase": "modify",
        }

    # modify + classifier re-selected the SAME dish → do NOT wipe prior mods
    if (
        selected is not None
        and state.get("turn_action") == "modify"
        and bound.get("RecipeName")
        and _same_recipe(selected, bound)
    ):
        print(
            f"--- BIND: same recipe '{bound.get('RecipeName')}' already bound on modify "
            "— preserving working ingredients ---"
        )
        return {
            "retrieved_recipes": [bound],
            "mode": "modify",
            "phase": "modify",
            "selected_name_or_index": None,
        }

    if selected is None:
        print("--- BIND FAILED: could not resolve selection ---")
        return {
            "turn_action": "gather_more",
            "mode": "clarify",
            "clarifying_question": (
                state.get("clarifying_question")
                or "Which dish did you mean? You can say the name or the number from the list."
            ),
            "phase": "await_selection" if candidates else "gather",
        }

    print(f"--- BOUND RECIPE: {selected.get('RecipeName')} ---")
    others = [r for r in candidates if r is not selected and r.get("recipe_id") != selected.get("recipe_id")]
    return {
        "current_recipe": selected,
        "current_recipe_ingredients": [],
        "total_nutrition": {},
        "retrieved_recipes": [selected] + others,
        "candidate_recipes": candidates,
        "phase": "modify" if state.get("turn_action") == "modify" else "await_selection",
        "mode": "modify" if state.get("turn_action") == "modify" else "detail",
        "modification_retry_count": 0,
        "validation_passed": None,
        "applied_modifications": [],
        "removed_raw_phrases": [],
        "substitution_map": {},
        "modification_context": {},
    }


def extract_constraints_node(state: SystemState):
    print("--- NODE: EXTRACTING CONSTRAINTS ---")
    bound = bool((state.get("current_recipe") or {}).get("RecipeName"))
    window = 3 if (state.get("turn_action") == "modify" and bound) else 2
    try:
        recent_human_messages = _recent_humans(state, window)
        chain = extraction_prompt | small_llm.with_structured_output(
            RecipeConstraints, method="json_schema", strict=True,
        )
        result = chain.invoke({
            "chat_history": recent_human_messages
        })
    except Exception as e:
        print(f"--- EXTRACT ERROR: constraint extraction failed ({e}) ---")
        traceback.print_exc()
        fallback_text = (state["messages"][-1].content or "").strip() if state.get("messages") else ""
        result = RecipeConstraints(
            search_query=fallback_text, search_type="ingredients", beverage=None, diets=[],
            excluded_ingredients=None, target_calories=None, target_protein=None,
            target_carbs=None, target_fat=None, target_servings=None,
            names_food=False,
        )

    print(f"--- SEARCH QUERY: {result.search_query} ---")
    print(f"--- SEARCH TYPE: {result.search_type} | names_food={result.names_food} ---")
    print(f"--- MACROS: Cal < {result.target_calories} | Pro > {result.target_protein}g ---")

    extracted_diets = list(dict.fromkeys(result.diets or []))
    # Deterministic alcohol fix: the small extractor sometimes returns "Alcoholic" for "alcohol-free".
    _recent_text = " ".join(
        str(getattr(m, "content", m)) for m in _recent_humans(state, window)
    ).lower()
    if NON_ALCOHOLIC_PATTERN.search(_recent_text):
        extracted_diets = ["Non-Alcoholic" if d == "Alcoholic" else d for d in extracted_diets]
        if "Non-Alcoholic" not in extracted_diets:
            extracted_diets.append("Non-Alcoholic")
        extracted_diets = list(dict.fromkeys(extracted_diets))
    raw_extracted_diets = list(extracted_diets)

    profile = get_profile(state)
    EXCLUSIVE_DIETS = {"Vegan", "Vegetarian", "Pescetarian"}
    turn_has_exclusive = any(d in EXCLUSIVE_DIETS for d in extracted_diets)
    extracted_diets += [
        d for d in profile.dietary_restrictions
        if d not in extracted_diets and not (d in EXCLUSIVE_DIETS and turn_has_exclusive)
    ]
    if extracted_diets:
        print(f"--- DIETS (turn + profile): {extracted_diets} ---")

    return {
        "search_query": result.search_query,
        "search_type": result.search_type,
        "names_food": result.names_food,
        "beverage": result.beverage,
        "diets": extracted_diets,
        "diet": extracted_diets[0] if extracted_diets else None,  # legacy mirror
        "raw_extracted_diet": ", ".join(raw_extracted_diets) if raw_extracted_diets else None,
        "excluded_ingredients": result.excluded_ingredients,
        "target_calories": result.target_calories,
        "target_protein": result.target_protein,
        "target_carbs": result.target_carbs,
        "target_fat": result.target_fat,
        "target_servings": result.target_servings,
        "requests_ingredient_changes": result.requests_ingredient_changes,
    }

def retrieve_recipes_node(state: dict):
    """Executes a semantic search in Qdrant applying the extracted filters with cross-encoder reranking.
    Retries with progressively relaxed constraints if the strict filter set returns
    nothing — macros relax first, then diet. excluded_ingredients NEVER relaxes
    (allergy safety data, not a preference)."""

    print("--- RETRIEVING RECIPES ---")

    query = state.get("search_query", "")
    search_type = state.get("search_type", "title")
    beverage = state.get("beverage", None)
    diets = state.get('diets') or ([state['diet']] if state.get('diet') else [])
    past_suggestions = state.get("past_suggestions", [])

    pz = build_personalization(state)
    # profile allergies merged at retrieval only (see note below)
    excluded_ingredients = list(dict.fromkeys(
        [*(state.get("excluded_ingredients") or []), *pz["excluded_ingredients"]]
    ))
    # explicit macros from this turn override the profile-derived per-meal ones, field by field
    explicit = {
        "target_calories_max": state.get("target_calories"),
        "target_protein_min": state.get("target_protein"),
        "target_carbs_max": state.get("target_carbs"),
        "target_fat_max": state.get("target_fat"),
    }
    macro_args = {**pz["macro_args"], **{k: v for k, v in explicit.items() if v is not None}}
    has_macros = bool(macro_args)

    # Most-relaxable diet first; anything not in DIET_RELAX_PRIORITY (allergy-style
    # diets) sorts last and is never dropped by the loop below.
    def _relax_rank(d):
        try:
            return DIET_RELAX_PRIORITY.index(d)
        except ValueError:
            return len(DIET_RELAX_PRIORITY)
    ordered_diets = sorted(diets, key=_relax_rank)

    stages = [{"label": "strict", "diets": list(ordered_diets), "macros": True}]
    if has_macros:
        stages.append({"label": "macros_relaxed", "diets": list(ordered_diets), "macros": False})

    remaining = list(ordered_diets)
    while remaining and remaining[0] in DIET_RELAX_PRIORITY:
        dropped_diet = remaining.pop(0)
        stages.append({
            "label": f"dropped_{dropped_diet.lower().replace(' ', '_')}",
            "diets": list(remaining),
            "macros": False,
        })

    results = []
    diagnostics = None
    retry_count = 0
    behavior = state.get("behavioral_preferences") or {}
    terms = preference_query_terms(
        {"favorite_foods": pz["preferred_terms"], "behavioral_preferences": behavior}
    )
    names_food = bool(state.get("names_food"))
    merged = merge_search_query(str(query or ""), terms)

    for i, stage in enumerate(stages):
        call_args = {
            "search_type": search_type,
            "beverage": beverage,
            "diets": stage["diets"],
            "excluded_ingredients": excluded_ingredients,
            "past_suggestions": past_suggestions,
            "user_id": state.get("user_id"),
        }
        if stage["macros"]:
            call_args.update(macro_args)

        found = search_recipes_batch([merged], **call_args, k=CANDIDATE_POOL) if merged else []
        hits = list(found[0] if found else [])
        if names_food:
            hits = keep_requested_foods(hits, str(query or ""))
        if (
            pz["preferred_terms"]
            or pz["disliked_ingredients"]
            or has_behavior(behavior)
        ):
            hits = personalize_rerank(
                hits,
                pz["preferred_terms"],
                pz["disliked_ingredients"],
                behavior,
            )
        results = hits[:5]
        if results:
            if i > 0:
                retry_count = i
                dropped = sorted(set(ordered_diets) - set(stage["diets"]))
                diagnostics = (
                    f"Couldn't find recipes matching the full request, so I relaxed constraints "
                    f"(stage: {stage['label']})"
                    + (f", dropping diet(s): {', '.join(dropped)}" if dropped else "")
                    + " to still show something relevant."
                )
            break
        print(f"--- RETRIEVAL: stage '{stage['label']}' returned 0 results, relaxing ---")

    updated_past_suggestions = list(past_suggestions)
    seen_titles = set(updated_past_suggestions)
    for recipe in results:
        title = recipe.get("RecipeName") or recipe.get("title")
        if title and title not in seen_titles:
            updated_past_suggestions.append(title)
            seen_titles.add(title)
        recipe["recommendation_reason"] = recommendation_reason(
            (recipe.get("personalization") or {}).get("matches") or [],
            state.get("user_language"),
        )

    return {
        "retrieved_recipes": results,
        "past_suggestions": updated_past_suggestions,
        "retrieval_retry_count": retry_count,
        "prior_search_diagnostics": diagnostics,
    }

def select_recipe_node(state: SystemState):
    """Legacy name — reorders candidates without collapsing to one recipe."""
    return reorder_candidates_node(state)

def _nutrition_from_per_serving_grams(grand_totals: dict, servings: int) -> dict:
    """grand_totals comes from grams_per_serving (already 1 person) — do not divide again."""
    servings = max(int(servings or 1), 1)
    per_serving = {key: round(value, 2) for key, value in grand_totals.items()}
    return {
        "per_serving": per_serving,
        "total": {key: round(value * servings, 2) for key, value in grand_totals.items()},
    }

def calculate_nutrition_node(state: SystemState):
    """Scale USDA nutrients by mapped grams_per_serving (already one person)."""

    print("--- NODE: INITIALIZING NUTRITION Calculation ---")

    # Keep prior mods: never rebuild a working list from the pristine recipe blob.
    if state.get("current_recipe_ingredients"):
        print("--- NUTRITION: preserving existing current_recipe_ingredients ---")
        return {}

    recipes = state.get("retrieved_recipes") or []
    bound = state.get("current_recipe") or {}
    if bound and bound.get("RecipeName"):
        recipe = bound
    elif recipes:
        recipe = recipes[0]
    else:
        print("--- WARNING: No recipes found to calculate. Skipping to end. ---")
        return {
            "current_recipe": None,
            "total_nutrition": {}
        }

    mapped_ingredients = recipe.get("mapped_ingredients", [])
    servings = recipe.get("estimated_servings", 1) or 1

    full_breakdown = []
    grand_totals = {}

    # 2. Batch fetch ingredient data from the 'ingredients' collection
    ingredient_ids = [ing.get("mapped_id") for ing in mapped_ingredients if ing.get("mapped_id")]

    db_ingredients = {}
    if ingredient_ids:
        retrieved_points = qdrant_client.retrieve(
            collection_name=INGREDIENT_COLLECTION_NAME,
            ids=ingredient_ids
        )
        db_ingredients = {point.id: point.payload for point in retrieved_points}

    # 3. Calculate from grams_per_serving (already 1 person)
    original_strings = recipe.get("ingredients", [])
    trans = fetch_recipe_translation(
        recipe.get("RecipeId") or recipe.get("recipe_id"),
        state.get("user_language"),
    )
    translated_strings = list((trans or {}).get("ingredients") or [])
    for i, ing_data in enumerate(mapped_ingredients):
        ing_id = ing_data.get("mapped_id")
        grams = ing_data.get("grams_per_serving", 0)

        if ing_id in db_ingredients:
            payload = db_ingredients[ing_id]
            calc_nutri = calculate_nutrition(payload, float(grams))
            orig_string = original_strings[i] if i < len(original_strings) else payload.get("Name")
            display_string = (
                translated_strings[i]
                if i < len(translated_strings)
                else orig_string
            )
            full_breakdown.append({
                "name": payload.get("Name"),
                "display_string": display_string,
                "is_modified": False,
                "weight_grams": grams,
                "nutrition": calc_nutri,
                "base_metadata": payload
            })

            for key, value in calc_nutri.items():
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    seed_totals = _nutrition_from_per_serving_grams(grand_totals, servings)
    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": full_breakdown,
        "total_nutrition": seed_totals,
        "seed_nutrition": seed_totals.get("per_serving", {}),
    }

_SERVING_QTY_RE = re.compile(
    r'^\s*(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?)'
    r'(\s*(?:to|-)\s*(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?))?'
)

def _parse_serving_qty(tok: str) -> float:
    return float(sum(fractions.Fraction(p) for p in tok.split()))

def _fmt_serving_qty(x: float) -> str:
    frac = fractions.Fraction(x).limit_denominator(4)
    if frac == 0:
        return f"{x:.2f}"
    whole = frac.numerator // frac.denominator
    rem = frac - whole
    if rem == 0:
        return str(whole)
    return f"{whole} {rem}" if whole else str(rem)

def _scale_leading_quantity(text: str, factor: float) -> str:
    """'2 Tbsp. olive oil' x2 -> '4 Tbsp. olive oil'. Counted items round to whole numbers."""
    m = _SERVING_QTY_RE.match(text or "")
    if not m:
        return text
    rest = text[m.end():]
    is_count = _ticks_for(rest) is _COUNT_TICKS

    def _scaled(tok: str) -> str:
        value = _parse_serving_qty(tok) * factor
        if is_count:
            return str(max(round(value), 1))
        return _fmt_serving_qty(value)

    new = _scaled(m.group(1))
    if m.group(3):
        new = f"{new} to {_scaled(m.group(3))}"
    return new + rest

def scale_servings_node(state: SystemState):
    print("--- NODE: SCALING SERVINGS ---")

    recipe = state.get("current_recipe", {})
    recipe_servings = recipe.get("estimated_servings", 1)
    target_servings = state.get("target_servings")

    if not target_servings or recipe_servings == target_servings:
        return state

    factor = target_servings / (recipe_servings or 1)

    ingredients = state.get("current_recipe_ingredients") or []
    grand_totals = {}
    for ing in ingredients:
        for key, value in (ing.get("nutrition") or {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

        if not ing.get("is_new_ingredient") and not ing.get("manually_reduced"):
            base = ing.get("scaled_display_string") or ing.get("display_string")
            if base:
                name = (ing.get("natural_name") or ing.get("name") or "").lower()
                category = _resolve_category(
                    (ing.get("base_metadata") or {}).get("unit_conversions", {}).get("category", ""),
                    name,
                )
                eff_factor = (
                    factor ** DAMPENING_EXPONENT
                    if category in DAMPENED_SCALING_CATEGORIES
                    else factor
                )
                ing["scaled_display_string"] = _scale_leading_quantity(base, eff_factor)

    recipe["estimated_servings"] = target_servings
    print(f"--- SERVINGS {recipe_servings} -> {target_servings} ---")

    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": ingredients,
        "total_nutrition": _nutrition_from_per_serving_grams(grand_totals, target_servings)
    }

def scale_macros_node(state: SystemState):
    print("--- NODE: SCALING MACROS ---")

    target_cal = state.get("target_calories")
    target_pro = state.get("target_protein")
    target_carbs = state.get("target_carbs")
    target_fat = state.get("target_fat")

    if not target_cal and not target_pro and not target_carbs and not target_fat:
        return state

    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})
    current_cal = current_nutri.get("Calories (kcal)", 0)
    current_pro = current_nutri.get("Protein (g)", 0)
    current_carbs = current_nutri.get("Carbohydrates (g)", 0)
    current_fat = current_nutri.get("Fat (g)", 0)

    if current_cal == 0:
        return state

    # Each target bounds the multiplier: ceilings give an upper limit, the protein floor a lower one.
    hi, lo = float("inf"), 0.0
    for target, current in ((target_cal, current_cal),
                            (target_carbs, current_carbs),
                            (target_fat, current_fat)):
        if target and current > 0:
            hi = min(hi, target / current)
    if target_pro and current_pro > 0:
        lo = target_pro / current_pro

    if lo <= hi:
        # One scale factor satisfies every target. Take the gentlest one inside the window.
        multiplier = min(max(1.0, lo), hi)
    else:
        # Scaling alone can't satisfy everything. Take whichever end misses the least.
        current_macros = {
            "Calories (kcal)": current_cal,
            "Protein (g)": current_pro,
            "Carbohydrates (g)": current_carbs,
            "Fat (g)": current_fat,
        }
        multiplier = min(
            (lo, hi),
            key=lambda m: _macro_overshoot({k: v * m for k, v in current_macros.items()}, state),
        )

    max_up = 2.0 if target_cal else 1.5  # without a calorie ceiling, don't turn the dish into a double portion
    multiplier = max(0.5, min(multiplier, max_up))
    print(f"--- FINAL MACRO MULTIPLIER: {round(multiplier, 2)} (window {round(lo, 2)}–{round(hi, 2)}) ---")

    if abs(multiplier - 1.0) < 0.01:
        return state  # nothing to scale, so don't re-snap the recipe for no reason

    def _rebuild(snap_mode):
        """snap_mode None = exact grams; otherwise 'nearest' / 'down' / 'up'."""
        rows, totals = [], {}
        for ing in state["current_recipe_ingredients"]:
            if ing.get("manually_reduced") or ing.get("is_new_ingredient"):
                new_ing = ing
            else:
                base_metadata = ing.get("base_metadata", {})
                category = base_metadata.get("unit_conversions", {}).get("category", "")
                dampen = category in DAMPENED_SCALING_CATEGORIES and not (
                    category == "oil" and multiplier < 1
                )
                effective_multiplier = multiplier ** DAMPENING_EXPONENT if dampen else multiplier
                target_weight = ing["weight_grams"] * effective_multiplier

                new_ing = {**ing}
                new_ing.setdefault("base_weight_grams", ing["weight_grams"])
                new_ing.setdefault("base_display_string", ing.get("display_string"))
                weight, display = _snap_weight_to_fraction(new_ing, target_weight, snap_mode or "nearest")
                if snap_mode is None:
                    weight = round(target_weight, 1)
                new_ing["weight_grams"] = weight
                if display:
                    new_ing["scaled_display_string"] = display
                new_ing["nutrition"] = calculate_nutrition(base_metadata, weight)

            rows.append(new_ing)
            for key, value in new_ing.get("nutrition", {}).items():
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0.0) + value
        return rows, totals

    # The exact-gram result is the reference. A snapped version is only accepted if it
    # doesn't miss the macro targets by more than ~0.5% worse than exact does.
    exact_rows, exact_totals = _rebuild(None)
    exact_miss = _macro_overshoot(exact_totals, state)

    chosen = None
    for snap_mode in ("nearest", "down" if multiplier < 1 else "up"):
        rows, totals = _rebuild(snap_mode)
        if _macro_overshoot(totals, state) <= exact_miss + 0.005:
            chosen = (rows, totals)
            break
    if chosen is None:
        chosen = (exact_rows, exact_totals)  # macros win over pretty fractions

    updated_ingredients, grand_totals = chosen
    servings = state.get("current_recipe", {}).get("estimated_servings", 1) or 1
    return {
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": _nutrition_from_per_serving_grams(grand_totals, servings)
    }

def _modification_context(state: SystemState, force_recompute: bool = False):
    """Shared front-matter: diet resolution, violator detection, likely-target matching.
    Computes once per modification request and caches to state."""

    if not force_recompute and state.get("modification_context"):
        print("--- USING CACHED MODIFICATION CONTEXT ---")
        return state["modification_context"]

    print("--- COMPUTING NEW MODIFICATION CONTEXT ---")
    current_ingredients = state.get("current_recipe_ingredients", [])
    recipe_name = state.get("current_recipe", {}).get("RecipeName", "")
    requested_diets, diet_source = resolve_requested_diets(state)
    latest_user_request = state["messages"][-1].content if state.get("messages") else ""

    ingredient_list_str = "\n".join([
        f"[{idx}] {i.get('display_string') or _shorten_for_prompt(i.get('name') or i.get('natural_name') or 'Unknown')} ({i['weight_grams']}g)"
        for idx, i in enumerate(current_ingredients)
    ])
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})

    excluded_ingredients = state.get("excluded_ingredients") or []
    excluded_ingredients_str = (
        ", ".join(excluded_ingredients) if excluded_ingredients else "None stated."
    )

    likely_target_indices = find_likely_target_indices(
        latest_user_request, current_ingredients, exact_only=bool(requested_diets)
    )
    if likely_target_indices:
        likely_targets_str = "\n".join([
            f"[{idx}] {current_ingredients[idx].get('display_string') or _shorten_for_prompt(current_ingredients[idx].get('name') or current_ingredients[idx].get('natural_name') or '')}"
            for idx in likely_target_indices
        ])
    else:
        likely_targets_str = "None detected via keyword match — infer the target from context."

    known_violators = []
    violator_indices = set()
    if requested_diets:
        positive_tags, negative_tags = split_diet_tags(requested_diets)
        for idx, ing in enumerate(current_ingredients):
            tags = ing.get("base_metadata", {}).get("dietary_tags", [])
            ing_id = ing.get("base_metadata", {}).get("ID")
            is_safe_fundamental = ing_id in SAFE_WORD_IDS
            if is_safe_fundamental:
                continue
            missing = [t for t in positive_tags if t not in tags]
            violating = [t for t in negative_tags if t in tags]
            if missing or violating:
                known_violators.append(f"[{idx}] {ing.get('natural_name', ing.get('name'))}")
                violator_indices.add(idx)
        violators_str = "\n".join(known_violators) if known_violators else "None explicitly detected by the database."
    else:
        violators_str = "None. No strict diet requested."

    active_diet_rules = "\n".join(
        DIET_RULES_MAP[d] for d in requested_diets if d in DIET_RULES_MAP
    ) or "- No strict standard dietary restrictions specified. Base adjustments purely on the user request."

    requested_diet_display = ", ".join(requested_diets) if requested_diets else "None"

    detected_intent = detect_intent(latest_user_request)
    has_macro_target = any(state.get(k) for k in ("target_calories", "target_protein", "target_carbs", "target_fat"))
    mentions_macro = bool(re.search(r"\b(?:calor\w*|kcal|protein\w*|carb\w*|fats?|macro\w*)\b", latest_user_request.lower()))
    if has_macro_target and (
        (detected_intent == "REDUCTION" and mentions_macro)   # "reduce the calories", not "reduce the sugar"
        or detected_intent.startswith("AMBIGUOUS")            # "make it vegan", "try again", etc.
    ):
        detected_intent = "MACRO_TARGET"

    return {
        "current_ingredients": current_ingredients,
        "recipe_name": recipe_name,
        "requested_diets": requested_diets,
        "requested_diet": requested_diet_display,
        "latest_user_request": latest_user_request,
        "ingredient_list_str": ingredient_list_str,
        "current_nutri": current_nutri,
        "likely_targets_str": likely_targets_str,
        "violators_str": violators_str,
        "violator_indices": list(violator_indices),
        "active_diet_rules": active_diet_rules,
        "detected_intent": detected_intent,
        "diet_source": diet_source,
        "excluded_ingredients_str": excluded_ingredients_str,
        "soft_prefs_str": format_substitution_prefs(state),
    }

def _resolve_modification_choice(options: list, selected):
    """Resolve a chat selection against pending_modification_options.
    Order: 1-based index -> exact label -> substring (best match if several) -> fuzzy."""
    if not options or selected is None:
        return None
    raw = str(selected).strip()
    if not raw:
        return None

    if raw.isdigit():
        idx = int(raw)
        return options[idx - 1] if 1 <= idx <= len(options) else None

    needle = raw.lower()

    # 1. An exact label match always wins.
    for opt in options:
        if needle == (opt.get("label") or "").lower():
            return opt

    # 2. Substring matches. If several labels overlap, take the closest one.
    contains = []
    for opt in options:
        label_l = (opt.get("label") or "").lower()
        if label_l and (needle in label_l or label_l in needle):
            contains.append((SequenceMatcher(None, needle, label_l).ratio(), opt))
    if contains:
        return max(contains, key=lambda pair: pair[0])[1]

    # 3. Fuzzy fallback.
    best, best_score = None, 0.0
    for opt in options:
        label_l = (opt.get("label") or "").lower()
        score = SequenceMatcher(None, needle, label_l).ratio()
        if score > best_score:
            best_score, best = score, opt
    return best if best_score >= 0.5 else None

def _resolved_substitute_names(strat, cache, selection_cache, current_ingredients=None) -> list:
    names, seen_old = [], set()
    for m in strat.modifications:
        if m.action != "substitute" or not m.new_ingredient_query:
            continue
        key = m.new_ingredient_query.lower()
        res = cache.get(key) or []
        sel = selection_cache.get(key)
        if not (res and sel is not None and 0 <= sel < len(res)):
            continue
        idx = m.old_ingredient_index
        if current_ingredients is not None and idx is not None and 0 <= idx < len(current_ingredients):
            old = current_ingredients[idx]
            old_id = (old.get("base_metadata") or {}).get("ID") or (old.get("name") or "").lower()
            if old_id in seen_old:
                continue    # same original ingredient listed twice (e.g. butter + butter for greasing)
            seen_old.add(old_id)
        r = res[sel]
        names.append((r["metadata"].get("NaturalName") or r["name"]).strip().lower())
    return names

def _category_mismatch(strat, current_ingredients, cache, selection_cache):
    """Meat replaced by a liquid or a counted 'piece' (e.g. lamb -> egg substitute)."""
    for m in strat.modifications:
        idx = m.old_ingredient_index
        if m.action != "substitute" or idx is None or not m.new_ingredient_query:
            continue
        if not (0 <= idx < len(current_ingredients)):
            continue
        old = current_ingredients[idx]
        old_name = (old.get("natural_name") or old.get("name") or "").lower()
        old_cat = _resolve_category(
            (old.get("base_metadata") or {}).get("unit_conversions", {}).get("category", ""), old_name)
        if old_cat != "meat":
            continue
        key = m.new_ingredient_query.lower()
        res = cache.get(key) or []
        sel = selection_cache.get(key)
        if not (res and sel is not None and 0 <= sel < len(res)):
            continue
        new = res[sel]
        new_name = (new["metadata"].get("NaturalName") or new["name"]).lower()
        new_cat = _resolve_category(
            (new.get("metadata") or {}).get("unit_conversions", {}).get("category", ""), new_name)
        if new_cat in ("liquid", "piece"):
            print(f"--- CATEGORY GUARD: '{old_name}' ({old_cat}) -> '{new_name}' ({new_cat}) ---")
            return f"'{old_name}' is a meat and cannot be replaced by '{new_name}'."
    return None

def _found_name(m, cache, selection_cache) -> str:
    key = (m.new_ingredient_query or "").lower()
    res = cache.get(key) or []
    sel = selection_cache.get(key)
    if res and sel is not None and 0 <= sel < len(res):
        r = res[sel]
        return r["metadata"].get("NaturalName") or r["name"]
    return m.new_ingredient_query or "?"


def _resulting_ingredients_str(strat, current_ingredients, cache, selection_cache) -> str:
    gone = {m.old_ingredient_index for m in strat.modifications
            if m.action in ("remove", "substitute") and m.old_ingredient_index is not None}
    reduced = {m.old_ingredient_index for m in strat.modifications
               if m.action == "reduce" and m.old_ingredient_index is not None}
    lines = [f"- {_ing_display(ing)}{' (reduced)' if i in reduced else ''}"
             for i, ing in enumerate(current_ingredients) if i not in gone]
    for m in strat.modifications:
        if m.action in ("substitute", "add") and m.new_ingredient_query:
            lines.append(f"- {_found_name(m, cache, selection_cache)} (new, ~{m.estimated_grams}g)")
    return "\n".join(lines)

def _single_option_result(ctx, retry_count, label, rationale, mods):
    opt = {"index": 1, "label": label, "rationale": rationale,
           "modifications": [m.model_dump() for m in mods]}
    ctx["ingredient_search_cache"], ctx["selection_cache"] = {}, {}
    return {
        "modification_context": ctx,
        "pending_modification_options": [opt],
        "proposed_modification_options": [opt],
        "dropped_modification_options": [],
        "selected_name_or_index": "1",
        "suspected_violators": ctx["violators_str"],
        "modification_plan": f"{label}: {rationale}",
        "phase": "modify",
        "propose_failed": False,
        "prior_search_diagnostics": "(handled in code)",
        "modification_retry_count": retry_count,
    }


def _reduction_keep_fraction(request: str) -> float:
    r = request.lower()
    if re.search(r"\b(half|halve|halved)\b", r):
        return 0.5
    if re.search(r"\b(a bit|a little|slightly|somewhat|tone down)\b", r):
        return 0.75
    if re.search(r"\b(much less|way less|a lot less|far less)\b", r):
        return 0.4
    return 0.6

def propose_modifications_node(state: SystemState):
    print("--- NODE: PROPOSING MODIFICATION STRATEGIES ---")

    retry_count = state.get("modification_retry_count", 0) or 0
    if state.get("validation_passed") is False or state.get("propose_failed"):
        retry_count += 1

    ctx = _modification_context(state, force_recompute=True)
    current_ingredients = ctx["current_ingredients"]

    macro_set = any(state.get(k) for k in
                    ("target_calories", "target_protein", "target_carbs", "target_fat"))
    if ctx["detected_intent"] == "REDUCTION" and not ctx.get("requested_diets") and not macro_set:
        idxs = find_likely_target_indices(ctx["latest_user_request"], current_ingredients)
        if 0 < len(idxs) <= 2:
            keep = _reduction_keep_fraction(ctx["latest_user_request"])
            mods = []
            for i in idxs:
                w = float(current_ingredients[i].get("weight_grams") or 0)
                if w <= 0:
                    mods = []
                    break
                mods.append(SingleModification(
                    action="reduce", old_ingredient_index=i,
                    ingredient_name=_ing_display(current_ingredients[i]),
                    new_ingredient_query=None, new_ingredient_display=None,
                    estimated_grams=round(w * keep, 2)))
            if mods:
                label = "Reduce " + ", ".join(_ing_display(current_ingredients[i]) for i in idxs)
                return _single_option_result(
                    ctx, retry_count, label,
                    f"Use about {int(keep * 100)}% of the original amount.", mods)

    if ctx["detected_intent"] == "REMOVAL" and not ctx.get("requested_diets"):
        idxs = find_likely_target_indices(ctx["latest_user_request"], current_ingredients)
        if 0 < len(idxs) <= 3:
            mods = [SingleModification(
                        action="remove", old_ingredient_index=i,
                        ingredient_name=_ing_display(current_ingredients[i]),
                        new_ingredient_query=None, new_ingredient_display=None,
                        estimated_grams=0) for i in idxs]
            label = "Remove " + ", ".join(_ing_display(current_ingredients[i]) for i in idxs)
            opt = {"index": 1, "label": label, "rationale": "Remove it as requested.",
                   "modifications": [m.model_dump() for m in mods]}
            ctx["ingredient_search_cache"], ctx["selection_cache"] = {}, {}
            return _single_option_result(ctx, retry_count, label, "Remove it as requested.", mods)

    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

    if (
        retry_count > 0
        and ctx.get("requested_diets")
        and not ctx.get("violator_indices")
        and not (state.get("excluded_ingredients") or [])
        and not macro_set
    ):
        print("--- PROPOSE: retry with no remaining violators — nothing left to change ---")
        return _single_option_result(
            ctx, retry_count, "No further changes needed",
            "Everything left in the recipe already fits the requested diet.", [])

    prior_feedback = state.get("validation_feedback") if retry_count > 0 else None

    common_vars = {
        "recipe_name": ctx["recipe_name"],
        "ingredient_list_str": ctx["ingredient_list_str"],
        "user_request": ctx["latest_user_request"],
        "detected_intent": ctx["detected_intent"],
        "requested_diet": ctx["requested_diet"],
        "diet_rules": ctx["active_diet_rules"],
        "system_violators": ctx["violators_str"],
        "likely_targets_str": ctx["likely_targets_str"],
        "known_substitutes_hint": _known_ingredients_hint(ctx["requested_diets"]),
        "target_calories": state.get("target_calories", "N/A"),
        "target_protein": state.get("target_protein", "N/A"),
        "target_carbs": state.get("target_carbs", "N/A"),
        "target_fat": state.get("target_fat", "N/A"),
        "current_calories": ctx["current_nutri"].get("Calories (kcal)", 0),
        "current_protein": ctx["current_nutri"].get("Protein (g)", 0),
        "current_carbs": ctx["current_nutri"].get("Carbohydrates (g)", 0),
        "current_fat": ctx["current_nutri"].get("Fat (g)", 0),
        "resolved_modification_diet": f"{ctx['requested_diet']} (via {ctx['diet_source']})",
        "excluded_ingredients": ctx["excluded_ingredients_str"],
        "soft_prefs": ctx["soft_prefs_str"],
        "prior_attempt_feedback": (
            f"{prior_feedback}\n\nPRIOR SEARCH RESULTS (what was actually tried last attempt — "
            f"choose a DIFFERENT search angle for anything marked NO MATCH or that the user's "
            f"prior selection rejected, don't just repeat the same query):\n{state.get('prior_search_diagnostics', 'N/A')}"
            if prior_feedback else "N/A"
        ),
    }

    try:
        strategies_chain = modification_strategies_prompt | intent_llm_base.with_structured_output(
            ModificationStrategyOptions, method="json_schema", strict=True
        )
        strategies_result = strategies_chain.invoke(common_vars)
    except Exception as e:
        print(f"--- PROPOSE ERROR: strategy generation failed ({e}) ---")
        traceback.print_exc()
        return {
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- Couldn't come up with modification options. Try a simpler or more specific request.",
            "propose_failed": True,
            "modification_retry_count": retry_count,
        }

    # Search every option's new ingredients BEFORE anything is shown to the user,
    # excluding anything already rejected on a prior retry for this same query.
    safety_net_keys = _augment_strategies_with_missed_violators(strategies_result.options, ctx)
    _dedup_same_index_mods(strategies_result.options)
    _dedup_same_query_adds(strategies_result.options)
    allowed_indices = set(
        find_likely_target_indices(ctx["latest_user_request"], current_ingredients, exact_only=bool(ctx.get("requested_diets")))
    )
    allowed_indices |= set(ctx.get("violator_indices") or [])
    for i, ing in enumerate(current_ingredients):          # allergy/exclusion matches
        name = _norm_ing(_ing_display(ing))
        if any(ex and ex.lower() in name for ex in (state.get("excluded_ingredients") or [])):
            allowed_indices.add(i)

    if ctx.get("requested_diets"):
        strategies_result.options = _drop_out_of_scope_edits(
            strategies_result.options, allowed_indices
        )

    strategies_result.options = _sanitize_strategies(
        strategies_result.options,
        current_ingredients,
        ctx.get("detected_intent", ""),
        allowed_indices,
        enforce_scope=not macro_set,
    )
    strategies_result.options = _dedup_same_display(strategies_result.options)
    _relabel_strategies(strategies_result.options, current_ingredients)

    rejected_by_query = state.get("rejected_ingredient_ids", {}) or {}
    ingredient_search_cache, availability_by_label, selection_cache = _search_all_option_ingredients(
        strategies_result, current_ingredients, ctx["requested_diets"], ctx["recipe_name"],
        rejected_by_query, safety_net_keys,
        macro_gap=_macro_gap_str(state, ctx["current_nutri"]) if macro_set else "N/A",
    )

    deduped_strats, duplicate_strats = _dedup_strategy_options(strategies_result.options, ingredient_search_cache)
    strategies_result.options = deduped_strats

    diagnostic_lines = []
    for label, avail_str in availability_by_label.items():
        diagnostic_lines.append(f"[{label}]\n{avail_str}")
    if rejected_by_query:
        rejected_summary = "; ".join(
            f'"{q}" (already rejected {len(ids)} candidate(s))' for q, ids in rejected_by_query.items()
        )
        diagnostic_lines.append(f"PREVIOUSLY REJECTED CANDIDATES: {rejected_summary}")
    search_diagnostics_str = "\n".join(diagnostic_lines) if diagnostic_lines else "(no ingredient searches performed)"

    validated_options = []
    dropped_options = [
        {"label": s.label, "rationale": s.rationale, "issue": f"Duplicate of '{keep}'"}
        for s, keep in duplicate_strats
    ]
    def _has_no_match(strat) -> bool:
        return "NO MATCH FOUND" in availability_by_label.get(strat.label, "")

    check_by_label = {}
    to_check, batch_inputs = [], []
    for strat in strategies_result.options:
        if _has_no_match(strat):  # coherence rule 1, decided in code (no LLM needed)
            check_by_label[strat.label] = ModificationCoherenceCheck(
                is_coherent=False, issue="A required ingredient has no match in the database."
            )
            continue

        names = _resolved_substitute_names(strat, ingredient_search_cache, selection_cache, current_ingredients)
        if len(names) != len(set(names)):
            check_by_label[strat.label] = ModificationCoherenceCheck(
                is_coherent=False, issue="Two substitutions resolve to the same replacement ingredient."
            )
            continue

        mismatch = _category_mismatch(strat, current_ingredients, ingredient_search_cache, selection_cache)
        if mismatch:
            check_by_label[strat.label] = ModificationCoherenceCheck(is_coherent=False, issue=mismatch)
            continue

        def _resolved_name(m) -> str:
            key = (m.new_ingredient_query or "").lower()
            res = ingredient_search_cache.get(key) or []
            sel = selection_cache.get(key)
            if res and sel is not None and 0 <= sel < len(res):
                r = res[sel]
                return r["metadata"].get("NaturalName", r["name"])
            return m.new_ingredient_query or "?"

        def _fmt_mod(m) -> str:
            old = m.ingredient_name or "?"
            if m.action == "substitute":
                return (f"- substitute idx={m.old_ingredient_index}: REMOVE '{old}' "
                        f"-> REPLACE WITH '{_resolved_name(m)}' (~{m.estimated_grams}g)")
            if m.action == "add":
                return f"- add '{_resolved_name(m)}' (~{m.estimated_grams}g)"
            return f"- {m.action} idx={m.old_ingredient_index}: '{old}' (~{m.estimated_grams}g)"

        mods_str = "\n".join(_fmt_mod(m) for m in strat.modifications) or "(no concrete changes listed)"
        to_check.append(strat)
        batch_inputs.append({
            **common_vars,
            "strategy_label": strat.label,
            "strategy_rationale": strat.rationale,
            "strategy_modifications_str": mods_str,
            "ingredient_availability_str": availability_by_label.get(strat.label, "(none)"),
            "resulting_ingredients_str": _resulting_ingredients_str(
                strat, current_ingredients, ingredient_search_cache, selection_cache),
        })

    if batch_inputs:  # only options that passed availability get the semantic check
        try:
            coherence_chain = modification_coherence_prompt | intent_llm_base.with_structured_output(
                ModificationCoherenceCheck, method="json_schema", strict=True
            )
            for strat, res in zip(to_check, coherence_chain.batch(batch_inputs)):
                check_by_label[strat.label] = res
        except Exception as e:
            print(f"--- COHERENCE BATCH ERROR (fail-open): {e} ---")
            for strat in to_check:
                check_by_label[strat.label] = ModificationCoherenceCheck(is_coherent=True, issue=None)

    coherence_results = [check_by_label[s.label] for s in strategies_result.options]

    for i, (strat, check) in enumerate(zip(strategies_result.options, coherence_results), start=1):
        if check.is_coherent:
            validated_options.append({
                "index": i,
                "label": strat.label,
                "rationale": strat.rationale,
                "modifications": [m.model_dump() for m in strat.modifications],
            })
        else:
            print(f"--- COHERENCE CHECK: dropped '{strat.label}' — {check.issue} ---")
            dropped_options.append({
                "label": strat.label,
                "rationale": strat.rationale,
                "issue": check.issue,
            })

    for i, opt in enumerate(validated_options, start=1):
        opt["index"] = i

    ctx["ingredient_search_cache"] = ingredient_search_cache
    ctx["selection_cache"] = selection_cache

    if not validated_options:
        return {
            "modification_context": ctx,
            "suspected_violators": ctx["violators_str"],
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- None of the proposed changes passed a coherence/availability check. Try rephrasing the request.",
            "proposed_modification_options": [],
            "dropped_modification_options": dropped_options,
            "prior_search_diagnostics": search_diagnostics_str + "\nREJECTED OPTIONS AND WHY:\n" + "\n".join(
                f"- {d['label']}: {d['issue']}" for d in dropped_options if "Duplicate of" not in (d.get("issue") or "")),
            "propose_failed": True,
            "modification_retry_count": retry_count,  # frozen — router decides whether to retry
        }

    if len(validated_options) == 1:
        print(f"--- PROPOSE: single option ('{validated_options[0]['label']}'), auto-applying ---")
        return {
            "modification_context": ctx,
            "pending_modification_options": validated_options,
            "proposed_modification_options": validated_options,
            "dropped_modification_options": dropped_options,
            "selected_name_or_index": "1",
            "suspected_violators": ctx["violators_str"],
            "modification_plan": f"{validated_options[0]['label']}: {validated_options[0]['rationale']}",
            "phase": "modify",
            "propose_failed": False,
            "prior_search_diagnostics": search_diagnostics_str,
            "modification_retry_count": retry_count,
        }

    return {
        "modification_context": ctx,
        "pending_modification_options": validated_options,
        "proposed_modification_options": validated_options,
        "dropped_modification_options": dropped_options,
        "suspected_violators": ctx["violators_str"],
        "modification_plan": "\n".join(f"{o['label']}: {o['rationale']}" for o in validated_options),
        "phase": "await_modification_selection",
        "propose_failed": False,
        "prior_search_diagnostics": search_diagnostics_str,
        "modification_retry_count": retry_count,
    }


def modification_options_reply_node(state: SystemState):
    print("--- NODE: MODIFICATION OPTIONS REPLY ---")
    options = state.get("pending_modification_options") or []
    lines = "\n".join(f"{i}. {o['label']} — {o['rationale']}" for i, o in enumerate(options, start=1))
    reply_language = reply_language_from_state(state)
    try:
        response = (modification_options_reply_prompt | small_llm).invoke({
            "options_str": lines,
        })
        text = (getattr(response, "content", "") or "").strip()
    except Exception as exc:
        print(f"--- MODIFICATION OPTIONS REPLY ERROR: {exc} ---")
        text = ""
    if not text:
        if is_vietnamese(reply_language):
            text = f"Mình có vài hướng chỉnh sửa cho bạn:\n\n{lines}\n\nBạn muốn chọn cách nào?"
        else:
            text = f"Here are a few ways to make that change:\n\n{lines}\n\nWhich one would you like?"
    return {"messages": [AIMessage(content=text)], "phase": "await_modification_selection"}


def apply_modification_node(state: SystemState):
    print("--- NODE: APPLYING SELECTED MODIFICATION ---")
    options = state.get("pending_modification_options") or []
    chosen = _resolve_modification_choice(options, state.get("selected_name_or_index"))

    if chosen is None:
        print("--- APPLY: selection did not resolve to a pending option, will re-prompt ---")
        return {}

    # READ FROM CACHE: Pull the NLP context from when the user originally asked
    ctx = _modification_context(state, force_recompute=False)
    current_ingredients = ctx["current_ingredients"]
    recipe_name = ctx["recipe_name"]
    requested_diets = ctx["requested_diets"]
    violators_str = ctx["violators_str"]

    mod_result = RecipeModifications(
        modifications=[SingleModification(**m) for m in chosen["modifications"]]
    )

    n_ingredients = len(current_ingredients)
    valid_modifications = []
    for mod in mod_result.modifications:
        if mod.old_ingredient_index is not None and not (0 <= mod.old_ingredient_index < n_ingredients):
            print(f"--- INDEX GUARD: dropping hallucinated index {mod.old_ingredient_index} ---")
            continue
        valid_modifications.append(mod)
    mod_result.modifications = valid_modifications

    # DUP GUARD: an "add" that duplicates a query already covered by a (possibly
    # reclassified) "substitute" in this same option would add the ingredient twice.
    substitute_queries = {
        mod.new_ingredient_query.strip().lower()
        for mod in mod_result.modifications
        if mod.action == "substitute" and mod.new_ingredient_query
    }
    deduped_modifications = []
    for mod in mod_result.modifications:
        if (
            mod.action == "add"
            and mod.new_ingredient_query
            and mod.new_ingredient_query.strip().lower() in substitute_queries
        ):
            print(f"--- DUP GUARD: dropping redundant add for '{mod.new_ingredient_query}' (already a substitute) ---")
            continue
        deduped_modifications.append(mod)
    mod_result.modifications = deduped_modifications

    substitution_map = dict(state.get("substitution_map") or {})
    for mod in mod_result.modifications:
        if mod.action == "substitute" and mod.old_ingredient_index is not None:
            old_ing = current_ingredients[mod.old_ingredient_index]
            substitution_map[str(mod.old_ingredient_index)] = {
                "old": old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name"),
                "new": mod.new_ingredient_query,
            }

    updated_ingredients = []
    applied_mods = list(state.get("applied_modifications") or [])
    removed_raw_phrases = list(state.get("removed_raw_phrases") or [])
    failed_searches = []
    new_rejected_ids = {}
    resolution_log = []

    mods_by_index = {}
    for mod in mod_result.modifications:
        if mod.old_ingredient_index is None:
            continue
        mods_by_index[mod.old_ingredient_index] = mod

    # Any diet violator the strategy missed was already patched into its own
    # modifications list at propose-time (see _augment_strategies_with_missed_violators),
    # and ran through the same coherence check as every other change — nothing
    # further to search or validate here.
    ingredient_search_cache = ctx.get("ingredient_search_cache", {}) or {}
    rejected_by_query = state.get("rejected_ingredient_ids", {}) or {}

    # --- candidate_mods now correctly includes the safety-net substitutions ---
    plain_adds = [mod for mod in mod_result.modifications if mod.action == "add" and mod.new_ingredient_query]
    indexed_substitutes = [mod for mod in mods_by_index.values() if mod.action == "substitute" and mod.new_ingredient_query]
    candidate_mods = _dedup_candidate_mods(plain_adds + indexed_substitutes)

    # --- adds + substitutes (cache-aware — skips anything already resolved
    # at propose-time, including the safety-net substitution if it survived
    # coherence) ---
    addsub_queries = []
    addsub_exclude_ids = []
    for mod in candidate_mods:
        cache_key = (mod.new_ingredient_query or "").lower()
        if cache_key in ingredient_search_cache:
            continue
        addsub_queries.append(mod.new_ingredient_query)
        prior_rejected = rejected_by_query.get(cache_key, [])
        if mod.action == "substitute" and mod.old_ingredient_index is not None:
            old_ing = current_ingredients[mod.old_ingredient_index]
            old_id = old_ing.get("base_metadata", {}).get("ID")
            addsub_exclude_ids.append(([old_id] if old_id is not None else []) + prior_rejected)
        else:
            addsub_exclude_ids.append(prior_rejected or None)

    fresh_addsub_results = iter([])
    if addsub_queries:
        print(f"--- ADD/SUB SEARCH: {len(addsub_queries)} uncached query(ies) ---")
        fresh_addsub_results = iter(search_ingredient_hybrid_batch.invoke({
            "queries": addsub_queries, "diets": requested_diets, "k": 7, "exclude_ids": addsub_exclude_ids,
        }))

    addsub_results = []
    for mod in candidate_mods:
        cache_key = (mod.new_ingredient_query or "").lower()
        if cache_key in ingredient_search_cache:
            addsub_results.append(ingredient_search_cache[cache_key])
        else:
            addsub_results.append(next(fresh_addsub_results))

    # PROCESS REMOVALS AND REDUCTIONS BY INDEX
    substitute_slot_by_index = {}
    substitute_indices = {mod.old_ingredient_index for mod in mod_result.modifications if mod.action == "substitute" and mod.old_ingredient_index is not None}
    for idx, ing in enumerate(current_ingredients):
        mod = mods_by_index.get(idx)
        if mod:
            if mod.action == "remove":
                display_name = ing.get("display_string") or ing.get("natural_name") or ing.get("name")
                applied_mods.append(f"- Removed: {display_name}")
                removed_raw_phrases.append(ing.get("display_string") or ing.get("name"))
                continue
            elif mod.action == "substitute":
                updated_ingredients.append(None)   # placeholder — filled in during pass 2
                substitute_slot_by_index[idx] = len(updated_ingredients) - 1
                continue
            elif mod.action == "reduce":
                if idx in substitute_indices:
                    continue
                mod.new_ingredient_query = None
                original_weight = ing["weight_grams"]
                MAX_REDUCTION_FRACTION = 0.75
                MIN_REDUCTION_FRACTION = 0.15
                proposed_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                if proposed_weight > original_weight * (1 - MIN_REDUCTION_FRACTION):
                    print(f"--- REDUCE GUARD: proposed {proposed_weight}g is barely below original {original_weight}g — falling back to 50% ---")
                    proposed_weight = round(original_weight * 0.5, 1)
                min_allowed_weight = original_weight * (1 - MAX_REDUCTION_FRACTION)
                new_weight = max(min(proposed_weight, original_weight * 0.95), min_allowed_weight)
                ing_copy = ing.copy()
                ing_copy.setdefault("base_weight_grams", original_weight)
                ing_copy.setdefault("base_display_string", ing.get("display_string"))
                snapped_weight, snapped_display = _snap_weight_to_fraction(ing_copy, new_weight, mode="down")
                if snapped_weight < min_allowed_weight:  # respect the 75% cap
                    snapped_weight, snapped_display = _snap_weight_to_fraction(ing_copy, new_weight, mode="nearest")
                if snapped_weight >= original_weight - 1e-6:
                    snapped_weight = round(new_weight, 1)
                    pct = int(round(snapped_weight / original_weight * 100))
                    snapped_display = f"{ing.get('display_string')} (~{pct}% of original amount)"
                ing_copy["weight_grams"] = snapped_weight
                if snapped_display:
                    ing_copy["scaled_display_string"] = snapped_display
                ing_copy["is_modified"] = True
                ing_copy["nutrition"] = calculate_nutrition(ing_copy.get("base_metadata", {}), ing_copy["weight_grams"])
                ing_copy["manually_reduced"] = True
                ing_copy["reduction_multiplier"] = snapped_weight / original_weight if original_weight > 0 else 1.0
                reduced_name = ing_copy.get("display_string") or ing_copy.get("natural_name") or ing_copy.get("name")
                applied_mods.append(f"- Reduced: {reduced_name} from {original_weight}g to {ing_copy['weight_grams']}g")
                updated_ingredients.append(ing_copy)
        else:
            updated_ingredients.append(ing.copy())

    macro_gap_str = _macro_gap_str(state, ctx.get("current_nutri") or {})
    show_macros = macro_gap_str != "N/A"

    # --- APPLY ADD/SUBSTITUTE RESULTS (using the single batched selection call) ---
    pending = []
    for mod, valid_results in zip(candidate_mods, addsub_results):
        if not valid_results:
            failed_searches.append(mod.new_ingredient_query)
            resolution_log.append({
                "query": mod.new_ingredient_query,
                "action": mod.action,
                "candidates": [],
                "best_index": None,
                "selected_name": None,
                "outcome": "zero_search_results",
            })

            continue
        options_str = "\n".join([
            f"[{idx}] {res['metadata'].get('NaturalName', res['name'])}"
            f"{(' ' + _macro_tag(res['metadata'])) if show_macros else ''}"
            for idx, res in enumerate(valid_results)
        ])
        pending.append({"mod": mod, "valid_results": valid_results, "options_str": options_str})

    sel_by_query_index = {}
    resolved_ingredient_index = {}
    plain_add_new_indices = []

    if pending:
        # Reuse the propose-time verdict where we have one; only ask the LLM
        # again for whatever wasn't resolved at propose time (safety-net
        # violator subs, or anything that was a cache miss earlier).
        selection_cache = ctx.get("selection_cache", {}) or {}
        needs_llm = []          # list of (pending_index, p)
        needs_llm_query_map = []  # parallel list: the batch-query-index -> pending_index

        for i, p in enumerate(pending):
            key = (p["mod"].new_ingredient_query or "").lower()
            if key in selection_cache:
                cached_idx = selection_cache[key]
                sel_by_query_index[i] = BatchSelectionItem(
                    query_index=i,
                    best_index=cached_idx if cached_idx is not None else -1,
                    estimated_grams=float(p["mod"].estimated_grams or 0.0),
                )
            else:
                needs_llm_query_map.append(i)
                needs_llm.append(p)

        if needs_llm:
            batched_queries_str = "\n\n".join([
                f"QUERY {j}: \"{p['mod'].new_ingredient_query}\"\nOptions:\n{p['options_str']}"
                for j, p in enumerate(needs_llm)
            ])
            batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
                BatchIngredientSelection, method="json_schema", strict=True
            )
            batch_result = batch_chain.invoke({
                "recipe_name": recipe_name,
                "requested_diet": ctx["requested_diet"],
                "batched_queries_str": batched_queries_str,
                "num_queries": len(needs_llm),
                "max_query_index": len(needs_llm) - 1,
                "macro_gap": macro_gap_str,
            })
            by_query_index = {}
            for sel in batch_result.selections:
                if 0 <= sel.query_index < len(needs_llm):
                    by_query_index[sel.query_index] = sel
                else:
                    print(f"--- BATCH SELECTION GUARD: dropping hallucinated query_index {sel.query_index} ---")

            selections = [
                by_query_index.get(j, BatchSelectionItem(query_index=j, best_index=-1, estimated_grams=0.0))
                for j in range(len(needs_llm))
            ]

            for j, sel in enumerate(selections):
                pending_idx = needs_llm_query_map[j]
                sel_by_query_index[pending_idx] = sel
                resolved_ingredient_index = {}

        for i, p in enumerate(pending):
            mod = p["mod"]
            valid_results = p["valid_results"]
            sel_item = sel_by_query_index.get(i)

            candidate_names = [r["metadata"].get("NaturalName", r["name"]) for r in valid_results]

            if sel_item is None:
                failed_searches.append(mod.new_ingredient_query)
                resolution_log.append({
                    "query": mod.new_ingredient_query,
                    "action": mod.action,
                    "candidates": candidate_names,
                    "best_index": None,
                    "selected_name": None,
                    "outcome": "no_selection_returned",
                })
                continue

            sel_idx = sel_item.best_index
            if sel_idx == -1 or not (0 <= sel_idx < len(valid_results)):
                failed_searches.append(mod.new_ingredient_query)
                shown_ids = [
                    r.get("metadata", {}).get("ID")
                    for r in valid_results if r.get("metadata", {}).get("ID") is not None
                ]
                key = (mod.new_ingredient_query or "").lower()
                new_rejected_ids.setdefault(key, []).extend(shown_ids)
                resolution_log.append({
                    "query": mod.new_ingredient_query,
                    "action": mod.action,
                    "candidates": candidate_names,
                    "best_index": sel_idx,
                    "selected_name": None,
                    "outcome": "rejected_or_out_of_range",
                })
                continue

            new_item = valid_results[sel_idx]
            new_name = new_item["metadata"].get("NaturalName", new_item["name"])
            if not _passes_semantic_safety_net(mod.new_ingredient_query, new_name):
                failed_searches.append(mod.new_ingredient_query)
                resolution_log.append({
                    "query": mod.new_ingredient_query, "action": mod.action,
                    "candidates": candidate_names, "best_index": sel_idx,
                    "selected_name": new_name, "outcome": "rejected_semantic_safety_net",
                })
                continue
            final_grams = sel_item.estimated_grams
            if final_grams is None or final_grams <= 0:
                final_grams = 5.0

            if (
                mod.action == "substitute"
                and mod.old_ingredient_index is not None
                and 0 <= mod.old_ingredient_index < len(current_ingredients)
            ):
                old_weight = current_ingredients[mod.old_ingredient_index].get("weight_grams") or 0
                if old_weight > 0:
                    final_grams = old_weight
            mod.estimated_grams = final_grams

            recipe_servings = (state.get("current_recipe") or {}).get("estimated_servings", 1) or 1

            alt_names = [
                r["metadata"].get("NaturalName", r["name"]) for i, r in enumerate(valid_results) if i != sel_idx
            ][:2]
            alt_str = f" (other options I found: {', '.join(alt_names)})" if alt_names else ""
            forced_display = None
            if mod.action == "substitute":
                if mod.old_ingredient_index is not None and 0 <= mod.old_ingredient_index < len(current_ingredients):
                    old_ing = current_ingredients[mod.old_ingredient_index]
                    old_name = old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name")
                    new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                    if new_name.lower() in old_name.lower():     # e.g. tamari entry whose short name is "soy sauce"
                        new_name = new_item["name"]
                    keep_prefix = _original_quantity_prefix(
                        old_ing.get("scaled_display_string") or old_ing.get("display_string")
                    )
                    new_display = (
                        f"{keep_prefix}{new_name.lower()}" if keep_prefix
                        else format_culinary_amount(new_name, float(mod.estimated_grams) * recipe_servings, new_item["metadata"])
                    )
                    forced_display = new_display if keep_prefix else None
                    applied_mods.append(f"- Substituted: {old_name} with {new_display}{alt_str}")
                    substitution_map.setdefault(str(mod.old_ingredient_index), {"old": old_name})["new"] = new_display
                else:
                    applied_mods.append(f"- Substituted with {new_item['name']} ({mod.estimated_grams}g){alt_str}")
            elif mod.action == "add":
                new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                applied_mods.append(f"- Added: {new_name} ({mod.estimated_grams}g){alt_str}")

            resolved_key = new_item["metadata"].get("ID", new_item["name"])

            if resolved_key in resolved_ingredient_index:
                # Same physical ingredient already landed in this pass via a
                # different query/mod (e.g. one "substitute" + one "add" that both
                # resolved to Soymilk) — merge into the existing line instead of
                # creating a second one.
                existing_idx = resolved_ingredient_index[resolved_key]
                existing = updated_ingredients[existing_idx]
                merged_weight = existing["weight_grams"] + mod.estimated_grams
                existing["weight_grams"] = merged_weight
                existing["nutrition"] = calculate_nutrition(new_item["metadata"], float(merged_weight))
                existing["is_modified"] = True
            else:
                new_nutrition = calculate_nutrition(new_item["metadata"], float(mod.estimated_grams))
                new_ing_dict = {
                    "name": new_item["name"],
                    "natural_name": new_item["metadata"].get("NaturalName", new_item["name"]),
                    "is_modified": True,
                    "is_new_ingredient": True,
                    "forced_display": forced_display,
                    "weight_grams": mod.estimated_grams,
                    "nutrition": new_nutrition,
                    "base_metadata": new_item["metadata"],
                }
                if mod.action == "substitute" and mod.old_ingredient_index in substitute_slot_by_index:
                    slot = substitute_slot_by_index[mod.old_ingredient_index]
                    updated_ingredients[slot] = new_ing_dict
                    resolved_ingredient_index[resolved_key] = slot
                else:
                    updated_ingredients.append(new_ing_dict)
                    resolved_ingredient_index[resolved_key] = len(updated_ingredients) - 1
                    if mod.action == "add" and mod.old_ingredient_index is None:
                        plain_add_new_indices.append((len(updated_ingredients) - 1, mod))

    unresolved_substitute_indices = [
        old_idx for old_idx, slot in substitute_slot_by_index.items() if updated_ingredients[slot] is None
    ]

    # MERGE GUARD: exactly one substitute failed and exactly one unrelated "add"
    # succeeded in this same pass -> almost always the planner's intended
    # replacement, just not linked by index. Fold them into a single
    # substitution so the response generator never sees a bare "NO replacement
    # could be found" for an ingredient that was, in fact, replaced.
    # (If there's more than one of either, it's ambiguous which pairs with
    # which, so we leave the original removal/addition logging alone.)
    if len(unresolved_substitute_indices) == 1 and len(plain_add_new_indices) == 1:
        old_idx = unresolved_substitute_indices[0]
        slot = substitute_slot_by_index[old_idx]
        add_pos, add_mod = plain_add_new_indices[0]

        old_ing = current_ingredients[old_idx]
        old_name = old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name")
        moved_ing = updated_ingredients[add_pos]
        new_name = moved_ing.get("natural_name") or moved_ing.get("name")

        # compute a display string specific to moved_ing here — don't reuse the loop's new_display
        recipe_servings = (state.get("current_recipe") or {}).get("estimated_servings", 1) or 1
        new_display = format_culinary_amount(
            new_name, float(moved_ing.get("weight_grams", 0)) * recipe_servings, moved_ing.get("base_metadata", {})
        )

        updated_ingredients[slot] = moved_ing
        updated_ingredients[add_pos] = None

        substitution_map[str(old_idx)] = {"old": old_name, "new": new_display}

        added_prefix = f"- Added: {new_name}"
        applied_mods[:] = [m for m in applied_mods if not m.startswith(added_prefix)]
        applied_mods.append(
            f"- Substituted: {old_name} with {new_name} ({moved_ing.get('weight_grams')}g)"
        )

        substitute_slot_by_index.pop(old_idx)

    for old_idx, slot in substitute_slot_by_index.items():
        if updated_ingredients[slot] is None:
            old_ing = current_ingredients[old_idx]
            old_name = old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name")
            applied_mods.append(
                f"- Removed (NO replacement could be found; do not claim a substitution): {old_name}"
            )
            substitution_map.pop(str(old_idx), None)
            removed_raw_phrases.append(old_name)
            if old_idx in set(ctx.get("violator_indices") or []):
                lost_mod = mods_by_index.get(old_idx)
                lost_query = lost_mod.new_ingredient_query if lost_mod else None
                while lost_query in failed_searches:
                    failed_searches.remove(lost_query)
    updated_ingredients = [ing for ing in updated_ingredients if ing is not None]

    grand_totals = {}
    for ing in updated_ingredients:
        for key, value in ing.get("nutrition", {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    servings = state.get("current_recipe", {}).get("estimated_servings", 1) or 1
    final_totals = _nutrition_from_per_serving_grams(grand_totals, servings)

    # Sync the bound recipe blob so a later nutrition rebuild cannot restore removed items.
    recipe = dict(state.get("current_recipe") or {})
    recipe["ingredients"] = [
        ing.get("display_string") or ing.get("natural_name") or ing.get("name") or ""
        for ing in updated_ingredients
    ]
    recipe["mapped_ingredients"] = [
        {
            "mapped_id": (ing.get("base_metadata") or {}).get("ID"),
            "mapped_name": ing.get("name"),
            "grams_per_serving": ing.get("weight_grams"),
            "total_grams": round((ing.get("weight_grams") or 0) * servings, 2),
            "aisle": (ing.get("base_metadata") or {}).get("aisle"),
        }
        for ing in updated_ingredients
    ]

    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": final_totals,
        "applied_modifications": applied_mods,
        "removed_raw_phrases": removed_raw_phrases,
        "failed_searches": failed_searches,
        "attempted_strategy_label": chosen.get("label"),
        "rejected_ingredient_ids": {
            **rejected_by_query,
            **{k: rejected_by_query.get(k, []) + v for k, v in new_rejected_ids.items()},
        },
        "ingredient_resolution_log": resolution_log,
        "suspected_violators": violators_str,
        "modification_plan": f"{chosen['label']}: {chosen['rationale']}",
        "substitution_map": substitution_map,
        "pending_modification_options": [],
        "resolved_modification_diet": f"{ctx['requested_diet']} (via {ctx['diet_source']})",
    }

def _section_text(lang: str) -> dict:
    if is_vietnamese(lang):
        return {
            "nutri": "**🔥 Dinh dưỡng (Mỗi khẩu phần):**",
            "ing": "**🥗 Nguyên liệu (Khẩu phần: {n}):**",
            "steps": "**👨‍🍳 Cách làm:**",
            "missing": "🛒 Bạn cần mua thêm: {items}.",
            "gap": "Lưu ý: món này chưa đạt mục tiêu: {items}. Bạn muốn mình tìm món khác gần hơn không?",
            "tip": "Bạn có thể nói mình chỉnh món này theo ý bạn.",
        }
    return {
        "nutri": "**🔥 Nutrition (Per Serving):**",
        "ing": "**🥗 Ingredients (Servings: {n}):**",
        "steps": "**👨‍🍳 Cooking Steps:**",
        "missing": "🛒 To make this dish, you will also need to pick up: {items}.",
        "gap": "Heads up: this doesn't fully meet your targets: {items}. Want me to look for a closer match?",
        "tip": "Tell me if you'd like to tweak this dish.",
    }

def _stem(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if re.search(r"(?:sh|ch|x|ss|o)es$", w):
        return w[:-2]
    if w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w

def _missing_indexes(query: str, ingredient_lines: list) -> list[int]:
    """Indexes of lines that match none of the comma-separated English search terms."""
    terms = [set(re.findall(r"[a-z0-9]+", t.lower())) for t in (query or "").split(",") if t.strip()]
    terms = [t for t in terms if t]
    terms = [{_stem(w) for w in t} for t in terms]
    if not terms:
        return []
    missing = []
    for index, line in enumerate(ingredient_lines):
        words = {_stem(w) for w in re.findall(r"[a-z0-9]+", line.lower())}
        if not any(t <= words for t in terms):
            missing.append(index)
    return missing


def _missing_from_query(query: str, ingredient_lines: list, display_lines: list | None = None) -> list:
    """Ingredient lines the user still needs to buy, shown in the reply language."""
    shown = display_lines if display_lines is not None else ingredient_lines
    missing = []
    for index in _missing_indexes(query, ingredient_lines):
        line = shown[index] if index < len(shown) else ingredient_lines[index]
        missing.append(strip_quantity(line).lower())
    return missing


def _target_gap_items(state, per_serving: dict, tol: float = 0.15) -> list:
    items = []
    for key, tkey, ceiling, label, unit in (
        ("Calories (kcal)", "target_calories", True, "calories", "kcal"),
        ("Protein (g)", "target_protein", False, "protein", "g"),
        ("Carbohydrates (g)", "target_carbs", True, "carbs", "g"),
        ("Fat (g)", "target_fat", True, "fat", "g"),
    ):
        target = state.get(tkey)
        if not target:
            continue
        cur = per_serving.get(key, 0) or 0
        if (ceiling and cur > target * (1 + tol)) or (not ceiling and cur < target * (1 - tol)):
            items.append(f"{label} {round(cur)}{unit} vs {'≤' if ceiling else '≥'}{target}{unit}")
    return items


def _recipe_intro(state, recipe: dict, nutrition_str: str, ingredient_lines: list) -> str:
    """One short LLM call. Returns '' on failure so the reply still renders."""
    per_serving = (state.get("total_nutrition") or {}).get("per_serving", {})
    has_targets = any(state.get(k) for k in ("target_calories", "target_protein", "target_carbs", "target_fat"))
    if not has_targets:
        target_status = "no targets"
    else:
        gaps = _target_gap_items(state, per_serving)
        target_status = ("NOT met: " + "; ".join(gaps)) if gaps else "met"

    key_ingredients = ", ".join(strip_quantity(l) for l in ingredient_lines[:6]) or "N/A"
    try:
        resp = (recipe_intro_prompt | small_llm).invoke({
            "recipe_name": recipe.get("RecipeName", ""),
            "servings": recipe.get("estimated_servings", 1),
            "key_ingredients": key_ingredients,
            "nutrition_str": nutrition_str,
            "target_status": target_status,
            "diets": ", ".join(state.get("diets") or []) or "None",
            "reason": recipe.get("recommendation_reason") or "N/A",
            "profile_str": format_profile_for_prompt(state),
            "chat_history": _recent_humans(state, 2),
        })
        return (resp.content or "").strip()
    except Exception as e:
        print(f"--- RECIPE INTRO ERROR (skipping paragraph): {e} ---")
        return ""
    
_LEADING_NUM_RE = re.compile(r"^[\d\.\s\)]+")

def _build_recipe_detail_text(
    state, recipe, nutrition_str, ingredient_lines, step_lines, lang,
    intro: str = "", english_ingredient_lines: list | None = None,
) -> str:
    s = _section_text(lang)
    name = recipe.get("RecipeName", "")
    servings = recipe.get("estimated_servings", 1)

    parts = [f"**🍽️ {name}**"]
    if intro:
        parts.append(intro)
    parts += [
        f"{s['nutri']}\n{nutrition_str}",
        f"{s['ing'].format(n=servings)}\n" + "\n".join(f"- {l}" for l in ingredient_lines),
        f"{s['steps']}\n" + "\n".join(f"{i + 1}. {_LEADING_NUM_RE.sub('', st)}" for i, st in enumerate(step_lines)),
    ]

    if state.get("search_type") == "ingredients" and state.get("mode") != "detail":
        missing = _missing_from_query(
            state.get("search_query") or "",
            english_ingredient_lines if english_ingredient_lines is not None else ingredient_lines,
            ingredient_lines,
        )
        if missing:
            parts.append(s["missing"].format(items=", ".join(missing)))

    if state.get("validation_passed") is False:
        gaps = _target_gap_items(state, (state.get("total_nutrition") or {}).get("per_serving", {}))
        if gaps:
            parts.append(s["gap"].format(items="; ".join(gaps)))

    return "\n\n".join(parts)

def generate_response_node(state: SystemState):
    """Generate LLM's respond based on current mode"""

    mode = state.get("mode")
    phase_after = "await_selection"
    if mode == "modify":
        phase_after = "modify"
    reply_language = reply_language_from_state(state)

    if mode == "clarify":
        question = state.get("clarifying_question", "I'd love to help! To get us started, are we looking for something to eat, something to drink, or planning for a get-together?")
        return {"messages": [AIMessage(content=question)], "phase": state.get("phase") or "gather"}

    if mode == "discuss":
        chat_history = _trim_history(state["messages"], 7)
        current_recipe = state.get("current_recipe")
        if current_recipe:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{current_recipe.get('RecipeName')}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        discuss_chain = discuss_prompt | small_llm
        response = discuss_chain.invoke({
            "chat_history": chat_history,
        })
        return {"messages": [response], "phase": state.get("phase") or "gather"}

    current_recipe = state.get("current_recipe")
    if not current_recipe:
        if is_vietnamese(reply_language):
            error_msg = (
                "🍽️ Mình đã tìm trong kho công thức nhưng chưa thấy món nào khớp tiêu chí đó. "
                "Bạn thử đổi món chính hoặc nguyên liệu chính nhé?"
            )
        else:
            error_msg = (
                "🍽️ I searched my pantry, but I couldn't find a recipe that fits those specific criteria! "
                "Could we try a different cuisine or maybe a different main ingredient?"
            )
        return {"messages": [AIMessage(content=error_msg)], "phase": "gather"}

    recipe_name = current_recipe.get("RecipeName", "")
    raw_directions = current_recipe.get("directions", [])
    instruction_str = "\n".join([f"{i+1}. {step}" for i, step in enumerate(raw_directions)])

    nutri = state.get("total_nutrition", {})
    full_nutrition_context = format_macro_nutrition(nutri.get("per_serving", nutri))

    # 1. Grab the original strings (for the measurements)
    raw_ingredients = current_recipe.get("ingredients", [])
    if mode != "modify":
        # Detail/suggest turns can still pass through scale_macros (targets persist in
        # state from the search turn), so show the scaled amounts next to scaled nutrition.
        # Match by original string, not index: calculate_nutrition_node skips unmapped
        # ingredients, so current_recipe_ingredients isn't index-aligned with this list.
        scaled_lookup = {}
        for ing in state.get("current_recipe_ingredients") or []:
            orig = ing.get("base_display_string") or ing.get("display_string")
            if orig and ing.get("scaled_display_string"):
                scaled_lookup[orig] = ing["scaled_display_string"]
        raw_ingredients = [scaled_lookup.get(s, s) for s in raw_ingredients]
    original_ingredient_list_str = "\n".join([f"- {ing}" for ing in raw_ingredients])

    if state.get("mode") == "modify":
        validation_passed = state.get("validation_passed", True)
        if not validation_passed:
            feedback = state.get("validation_feedback", "The requested modifications couldn't be satisfied.")
            attempted = state.get("attempted_strategy_label")
            if attempted:
                feedback = f"(Attempted: {attempted})\n{feedback}"

            response = small_llm.invoke(
                rejection_prompt.invoke({
                    "feedback": feedback,
                }).to_messages() + state["messages"][-3:]
            )
            return {"messages": [response], "phase": phase_after}

    # --- NORMAL SUCCESS PATH ---
        current_ingredients = state.get("current_recipe_ingredients", [])
        applied_mods = state.get("applied_modifications", [])
        applied_mods_str = "\n".join(applied_mods) if applied_mods else "No structural ingredient changes applied."
        updated_nutrition = state.get("total_nutrition", {}).get("per_serving", {})

        full_nutrition_context = format_macro_nutrition(updated_nutrition)

        updated_db_ingredients_list = []
        for ing in current_ingredients:
            if ing.get("is_new_ingredient"):
                name = ing.get('natural_name', ing.get('name'))
                meta = ing.get('base_metadata', {})
                recipe_servings = current_recipe.get("estimated_servings", 1) or 1
                formatted_string = ing.get("forced_display") or format_culinary_amount(name, ing['weight_grams'] * recipe_servings, meta)
                updated_db_ingredients_list.append(f"- {formatted_string}")
            elif ing.get("scaled_display_string") or ing.get("manually_reduced"):
                final_display = ing.get("scaled_display_string") or ing.get(
                    "display_string", ing.get("natural_name", ing.get("name"))
                )
                suffix = " (Reduced)" if ing.get("manually_reduced") else ""
                updated_db_ingredients_list.append(f"- {final_display}{suffix}")
            else:
                display = ing.get('display_string', ing.get('natural_name', ing.get('name')))
                updated_db_ingredients_list.append(f"- {display}")
        final_user_ingredients = "\n".join(updated_db_ingredients_list)

        # Servings-only turn: nothing was edited, so skip the modification writer
        # (no "(Modified)" title, no invented acknowledgment, no step rewrite).
        if (
            state.get("target_servings")
            and state.get("requests_ingredient_changes") is not True
            and not applied_mods
        ):
            servings = current_recipe.get("estimated_servings", 1)
            if is_vietnamese(reply_language):
                nutri_header = "**🔥 Dinh dưỡng (Mỗi khẩu phần):**"
                ing_header = f"**🥗 Nguyên liệu (Khẩu phần: {servings}):**"
                steps_header = "**👨‍🍳 Cách làm:**"
            else:
                nutri_header = "**🔥 Nutrition (Per Serving):**"
                ing_header = f"**🥗 Ingredients (Servings: {servings}):**"
                steps_header = "**👨‍🍳 Cooking Steps:**"
            servings_text = (
                f"**🍽️ {recipe_name}**\n\n"
                f"{nutri_header}\n{full_nutrition_context}\n\n"
                f"{ing_header}\n{final_user_ingredients}\n\n"
                f"{steps_header}\n{instruction_str}"
            )
            return {"messages": [AIMessage(content=servings_text)], "phase": phase_after}

        only_reductions = bool(
            applied_mods
            and all(str(m).startswith("- Reduced:") for m in applied_mods)
            and not state.get("removed_raw_phrases")
            and not state.get("substitution_map")
            and not any(i.get("is_new_ingredient") for i in current_ingredients)
        )
        if only_reductions:
            servings = current_recipe.get("estimated_servings", 1)
            changes = []
            for ing in current_ingredients:
                if ing.get("manually_reduced"):
                    before = ing.get("base_display_string") or ing.get("display_string") or ing.get("name")
                    after = ing.get("scaled_display_string") or ing.get("display_string") or ing.get("name")
                    changes.append(f"- {before} → {after}")
            changes_str = "\n".join(changes)
            if is_vietnamese(reply_language):
                ack = f"Mình đã giảm lượng nguyên liệu theo yêu cầu của bạn:\n{changes_str}"
                nutri_header = "**🔥 Dinh dưỡng (Mỗi khẩu phần):**"
                ing_header = f"**🥗 Nguyên liệu (Khẩu phần: {servings}):**"
                steps_header = "**👨‍🍳 Cách làm:**"
                suffix = "(Đã chỉnh sửa)"
            else:
                ack = f"I reduced the amounts as you asked:\n{changes_str}"
                nutri_header = "**🔥 Nutrition (Per Serving):**"
                ing_header = f"**🥗 Ingredients (Servings: {servings}):**"
                steps_header = "**👨‍🍳 Cooking Steps:**"
                suffix = "(Modified)"
            reduced_text = (
                f"**🍽️ {recipe_name} {suffix}**\n\n{ack}\n\n"
                f"{nutri_header}\n{full_nutrition_context}\n\n"
                f"{ing_header}\n{final_user_ingredients}\n\n"
                f"{steps_header}\n{instruction_str}"
            )
            return {"messages": [AIMessage(content=reduced_text)], "phase": phase_after}

        raw_phrases_list = state.get("removed_raw_phrases", [])

        change_lines = []
        for phrase in state.get("removed_raw_phrases") or []:
            change_lines.append(f"- REMOVED: {phrase}")
        for v in (state.get("substitution_map") or {}).values():
            if v.get("new"):
                change_lines.append(f"- SUBSTITUTED: {v['old']} -> {v['new']}")
        for ing in current_ingredients:
            if ing.get("manually_reduced"):
                before = ing.get("base_display_string") or ing.get("display_string") or ing.get("name")
                after = ing.get("scaled_display_string") or before
                change_lines.append(f"- REDUCED: {before} -> {after}")
        changes_str = "\n".join(change_lines) or "None"

        new_ingredients_str = "\n".join(
            f"- {ing.get('natural_name') or ing.get('name')}"
            for ing in current_ingredients if ing.get("is_new_ingredient")
        ) or "None"

        print("Original cooking instructions: ", instruction_str)

        steps_chain = modification_steps_prompt | intent_llm_base.with_structured_output(
            RecipeSteps,
            method="json_schema",
            strict=True,
        )

        steps_response = steps_chain.invoke({
            "recipe_name": recipe_name,
            "original_ingredient_list": original_ingredient_list_str,
            "updated_db_ingredients": final_user_ingredients,
            "new_ingredients_str": new_ingredients_str,
            "changes_str": changes_str,
            "instruction_str": instruction_str,
        })
    
        print("LLM's rewritten: ", steps_response)

        # if len(steps_response.ingredients or []) != len(current_ingredients):
        #     print(
        #         f"--- STEPS: ingredient count mismatch (LLM={len(steps_response.ingredients or [])}, "
        #         f"actual={len(current_ingredients)}) — discarding LLM ingredient list ---"
        #     )
        #     steps_response.ingredients = []

        # 1. Deterministic pass — cheap, catches direct named mentions
        current_names = [ing.get("name", "") for ing in current_ingredients]
        steps_response.steps = _patch_stale_steps(
            steps_response.steps, [], state.get("substitution_map", {})
        )
        stale_issues = _find_stale_references(
            steps_response.steps, raw_phrases_list, current_names
        )
        if stale_issues:
            print(f"--- STEPS: {len(stale_issues)} stale named reference(s), patching deterministically ---")
            steps_response.steps = _patch_stale_steps(
                steps_response.steps, raw_phrases_list, state.get("substitution_map", {})
            )

        # 2. Targeted pass — only for pronouns still pointing at a changed ingredient
        ambiguous = _find_ambiguous_pronoun_steps(
            steps_response.steps,
            raw_directions,
            state.get("substitution_map", {}),
            raw_phrases_list,
        )
        if ambiguous:
            print(f"--- STEPS: {len(ambiguous)} ambiguous pronoun reference(s), targeted fix ---")
            steps_response.steps = _fix_ambiguous_steps(
                steps_response.steps, ambiguous
            )

        rewritten_steps = "\n".join([
            f"{i + 1}. " + re.sub(r'^[\d\.\s\)]+', '', step)
            for i, step in enumerate(steps_response.steps)
        ])
        translated_ingredients = final_user_ingredients
        display_title = (steps_response.recipe_title or recipe_name).strip() or recipe_name

        target_lines = []
        if state.get("target_calories"):
            diff = abs(nutri.get("per_serving", {}).get("Calories (kcal)", 0) - state.get("target_calories"))
            note = " *(Note: Scaled as close as possible without ruining recipe proportions)*" if diff > 5 else ""
            target_lines.append(f"Target calories: ≤{state.get('target_calories')} kcal{note}")
        if state.get("target_protein"):
            diff = abs(nutri.get("per_serving", {}).get("Protein (g)", 0) - state.get("target_protein"))
            note = " *(Note: Scaled as close as possible without ruining recipe proportions)*" if diff > 2 else ""
            target_lines.append(f"Target protein: ≥{state.get('target_protein')}g{note}")
        if state.get("target_carbs"):
            diff = abs(nutri.get("per_serving", {}).get("Carbohydrates (g)", 0) - state.get("target_carbs"))
            note = " *(Note: Scaled as close as possible without ruining recipe proportions)*" if diff > 2 else ""
            target_lines.append(f"Target carbs: ≤{state.get('target_carbs')}g{note}")
        targets_note = ("\n" + "\n".join(target_lines)) if target_lines else ""

        servings = current_recipe.get("estimated_servings", 1)
        if is_vietnamese(reply_language):
            nutri_header = "**🔥 Dinh dưỡng (Mỗi khẩu phần):**"
            ing_header = f"**🥗 Nguyên liệu (Khẩu phần: {servings}):**"
            steps_header = "**👨‍🍳 Cách làm:**"
            modified_suffix = "(Đã chỉnh sửa)"
        else:
            nutri_header = "**🔥 Nutrition (Per Serving):**"
            ing_header = f"**🥗 Ingredients (Servings: {servings}):**"
            steps_header = "**👨‍🍳 Cooking Steps:**"
            modified_suffix = "(Modified)"

        print("Final instructions: ", rewritten_steps)

        final_text = (
            f"**🍽️ {display_title} {modified_suffix}**\n\n"
            f"{steps_response.acknowledgment}\n\n"
            f"{nutri_header}\n"
            f"{full_nutrition_context}{targets_note}\n\n"
            f"{ing_header}\n"
            f"{translated_ingredients}\n\n"
            f"{steps_header}\n"
            f"{rewritten_steps}"
        )
        response = AIMessage(content=final_text)

    else:
        title, loc_ingredients, loc_directions = localized_recipe_copy(
            current_recipe, state.get("user_language")
        )
        translated = bool(loc_ingredients) and loc_ingredients != list(current_recipe.get("ingredients") or [])
        # Keep macro-scaled amounts for English; translated lines are unscaled
        ingredient_lines = loc_ingredients if translated else list(raw_ingredients)
        step_lines = loc_directions or list(raw_directions)
        display_recipe = {**current_recipe, "RecipeName": title or recipe_name}
        text = _build_recipe_detail_text(
            state, display_recipe,
            full_nutrition_context, ingredient_lines, step_lines, reply_language,
            intro=_recipe_intro(state, display_recipe, full_nutrition_context, ingredient_lines),
            english_ingredient_lines=list(raw_ingredients),
        )
        response = AIMessage(content=text)
    return {"messages": [response], "phase": phase_after}

def summarize_memory_node(state: SystemState):
    print("--- NODE: SUMMARIZING MEMORY ---")
    messages = state["messages"]

    # Only count actual conversation turns
    conversational = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    print(f"--- SUMMARIZER: total={len(messages)}, conversational={len(conversational)} ---")

    if len(conversational) <= 6:
        return {}

    # Compress only conversational messages, keep the last exchange intact
    conv_to_compress = conversational[:-2]
    if not conv_to_compress:
        return {}

    history_text_full = "\n".join([f"{m.type}: {m.content}" for m in conv_to_compress])

    compression_chain = short_summarization_prompt | small_llm
    compressed = compression_chain.invoke({"history_text": history_text_full})

    summary_message = SystemMessage(
        content=f"Summary of previous conversation:\n{compressed.content}"
    )

    delete_commands = [RemoveMessage(id=m.id) for m in conv_to_compress]

    return {
        "messages": delete_commands + [summary_message]
    }

def validate_recipe_node(state: SystemState):
    print("--- NODE: VALIDATING RECIPE (DETERMINISTIC ONLY) ---")

    current_ingredients = state.get("current_recipe_ingredients", [])
    nutri = state.get("total_nutrition", {}).get("per_serving", {})

    target_cal = state.get("target_calories")
    target_pro = state.get("target_protein")
    target_carbs = state.get("target_carbs")
    target_fat = state.get("target_fat")
    active_diets, diet_source = resolve_requested_diets(state)
    print(f"--- VALIDATE: active_diets={active_diets} (resolved via {diet_source}) ---")

    deterministic_errors = []

    # 0. Sanity floor: a modified dish that ends up nutritionally negligible is broken,
    #    even if it technically clears every macro tolerance below.
    per_serving_cal = nutri.get("Calories (kcal)", 0)
    if per_serving_cal < 50:
        deterministic_errors.append(
            f"The changes needed to hit your target would leave almost nothing of the dish "
            f"({per_serving_cal} kcal/serving) — that's not a real fix."
        )

    # 0b. Sanity floor/ceiling on macros the user did NOT target — hitting one target by
    #     wrecking another isn't a real fix, even within the 15% tolerance below.
    per_serving_pro = nutri.get("Protein (g)", 0)
    per_serving_carbs = nutri.get("Carbohydrates (g)", 0)
    per_serving_fat = nutri.get("Fat (g)", 0)

    seed = state.get("seed_nutrition") or {}

    def _collapsed(key, current, abs_floor):
        """True only if the macro was meaningfully present in the seed and got wrecked."""
        base = seed.get(key, 0) or 0
        if base < abs_floor * 2:   # dish never had much of it, so don't flag it
            return False
        return current < max(abs_floor, base * 0.4)

    if per_serving_cal >= 50:
        if not target_pro and (target_cal or target_carbs or target_fat) \
                and _collapsed("Protein (g)", per_serving_pro, 5):
            deterministic_errors.append(
                f"Hitting the other targets dropped protein to {per_serving_pro}g/serving — "
                f"that's not a real version of this dish."
            )
        if not target_carbs and (target_cal or target_pro or target_fat) \
                and _collapsed("Carbohydrates (g)", per_serving_carbs, 3):
            deterministic_errors.append(
                f"Hitting the other targets dropped carbs to {per_serving_carbs}g/serving, "
                f"which is implausible for this dish."
            )
        if not target_fat and (target_cal or target_pro or target_carbs) \
                and _collapsed("Fat (g)", per_serving_fat, 1):
            deterministic_errors.append(
                f"Hitting the other targets dropped fat to {per_serving_fat}g/serving, "
                f"which is implausible for this dish."
            )
    if not target_cal and target_pro and per_serving_cal > 1000:
        deterministic_errors.append(
            f"Hitting the protein target pushed calories to {per_serving_cal} kcal/serving — "
            f"that's far outside a normal serving."
        )

    # 1. Catch Database Failures
    failed_searches = state.get("failed_searches", [])
    if failed_searches:
        missing_items = ", ".join(failed_searches)
        deterministic_errors.append(f"I couldn't find good matches in my pantry for: {missing_items}.")

   # 2. Check Macro Tolerances
    tolerance = 0.15
    if target_cal:
        curr_cal = nutri.get("Calories (kcal)", 0)
        if curr_cal > target_cal * (1 + tolerance):
            deterministic_errors.append(f"I couldn't get the calories low enough (it's currently at {curr_cal} kcal).")

    if target_pro:
        curr_pro = nutri.get("Protein (g)", 0)
        if curr_pro < target_pro * (1 - tolerance):
            deterministic_errors.append(f"I couldn't get the protein high enough (it's currently at {curr_pro}g).")

    if target_carbs:
        curr_carbs = nutri.get("Carbohydrates (g)", 0)
        if curr_carbs > target_carbs * (1 + tolerance):
            deterministic_errors.append(f"I couldn't get the carbs low enough (it's currently at {curr_carbs}g).")

    if target_fat:
        curr_fat = nutri.get("Fat (g)", 0)
        if curr_fat > target_fat * (1 + tolerance):
            deterministic_errors.append(f"I couldn't get the fat low enough (it's currently at {curr_fat}g).")

    # 3. Dietary & Target checks
    if active_diets:
        positive_tags, negative_tags = split_diet_tags(active_diets)
        for ing in current_ingredients:
            tags = ing.get("base_metadata", {}).get("dietary_tags", [])
            ing_id = ing.get("base_metadata", {}).get("ID")
            is_safe_fundamental = ing_id in SAFE_WORD_IDS
            if is_safe_fundamental:
                continue
            missing = [t for t in positive_tags if t not in tags]
            violating = [t for t in negative_tags if t in tags]
            if missing or violating:
                deterministic_errors.append(
                    f"I couldn't successfully replace the '{ing.get('name')}' to make it {', '.join(active_diets)}."
                )

    # Format the final string so the LLM knows how to apologize gracefully
    if deterministic_errors:
        combined_feedback = "Politely apologize to the user and explain that you couldn't fulfill their request. Reasons: " + " ".join(deterministic_errors)
        print(f"--- VALIDATION STATUS: FAIL ---")
        print(f"--- FEEDBACK: {combined_feedback} ---")
        return {
            "validation_passed": False,
            "validation_feedback": combined_feedback,
        }

    print("--- VALIDATION STATUS: PASS ---")
    return {
        "validation_passed": True,
        "validation_feedback": "Pass",
    }