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
    RecipeSelection,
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
    suggest_recipe,
)
from .prompts import (
    turn_decision_prompt,
    gather_prompt,
    candidate_reply_prompt,
    need_selection_prompt,
    extraction_prompt,
    recipe_selection_prompt,
    discuss_prompt,
    generation_prompt_title,
    generation_prompt_ingredients,
    modification_strategies_prompt,
    modification_coherence_prompt,
    modification_options_reply_prompt,
    short_summarization_prompt,
    batch_ingredient_selection_prompt,
    modification_steps_prompt,
    ambiguous_step_fix_prompt,
    rejection_prompt,
)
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


def classify_request_phase(request_node_latencies: dict) -> str:
    """Classify a single request (the nodes that fired during ONE
    run_agent_turn call) by the furthest phase it reached."""
    executed_nodes = set(request_node_latencies.keys())
    for phase in PHASE_PRECEDENCE:
        if executed_nodes & PHASE_TRIGGER_NODES[phase]:
            return phase
    return "suggest"  # never reached propose/apply — pure suggest/retrieval/chat turn

DIET_RULES_MAP = {
    "Vegan": "- Compliant: Plant-based foods, fruits, vegetables, grains, legumes, nuts, seeds, mushrooms, vegetable oils, water, dry spices.\n- VIOLATIONS: Animal meats, poultry, fish, seafood, dairy (milk, butter, cheese, cream, yogurt), eggs, honey, gelatin, lard.",
    "Vegetarian": "- Compliant: Plant-based foods, grains, nuts, seeds, dairy, eggs, honey.\n- VIOLATIONS: Land meats, poultry, fish, seafood, gelatin, lard, meat-based broths.",
    "Pescetarian": "- Compliant: Plant-based foods, dairy, eggs, fish, shellfish, seafood.\n- VIOLATIONS: Land animal meats (beef, pork, lamb), poultry (chicken, turkey).",
    "Gluten Free": "- Compliant: Rice, corn, potatoes, quinoa, meats, fish, eggs, dairy, fruits, vegetables, pure oils, and gluten-free flours (rice flour, almond flour, sorghum flour, cottonseed flour, corn flour, oat flour if certified GF).\n- VIOLATIONS: Wheat, barley, rye, wheat/barley/rye-derived flour, traditional wheat pasta, bread, soy sauce (unless GF), seitan, breading.",
    "Dairy Free": "- Compliant: Plant-based foods, meats, fish, eggs, plant milks, plant oils.\n- VIOLATIONS: Milk, butter, cheese, heavy cream, yogurt, sour cream, ghee, whey.",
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

def _diet_mentioned(diet_key: str, text: str) -> bool:
    """Word-boundary check for whether `diet_key` is actually named in `text`.
    Plain substring checks let 'Alcoholic' match inside 'non-alcoholic' — this
    guards against that by refusing to match 'Alcoholic' when preceded by 'non'."""
    phrase = re.escape(diet_key.lower()).replace(r"\-", r"[\s-]?")
    pattern = r"\b" + phrase + r"\b"
    if diet_key == "Alcoholic":
        pattern = r"(?<!non)(?<!non-)(?<!non )" + pattern
    return bool(re.search(pattern, text))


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

GENERIC_INGREDIENT_WORDS = {
    "raw", "fresh", "dried", "cooked", "with", "salt", "salted", "sweet",
    "without", "added", "canned", "part", "skim", "reduced", "whole",
    "light", "regular", "table", "plain", "natural", "prepared",
}

SHORT_INGREDIENT_WORDS = {"nut", "nuts", "soy", "egg", "eggs", "fat", "oil", "ham", "cod"}

REMOVAL_SIGNAL_WORDS = {"remove", "take out", "leave out", "without", "no more", "get rid of", "omit", "allergic", "allergy"}
REDUCTION_SIGNAL_WORDS = {"less", "reduce", "lighter", "lower", "tone down", "cut back", "a bit less", "not as much"}

SAFE_WORDS = ["water", "ice", "salt", "pepper", "baking soda", "baking powder", "yeast", "spice", "extract"]

# Preferred display unit per category, checked in order. Falls through to
# the next unit if grams/that-unit rounds to something too small (<0.1).
CATEGORY_UNIT_PREFERENCE = {
    "grain": ["package", "box", "cup"],
    "noodle": ["package", "box"],
    "liquid": ["cup", "bottle", "container"],
    "oil": ["bottle", "cup"],
    "spice": ["cup"],
    "herb": ["cup"],
    "wrapper": ["package"],
    "powder": ["cup", "container"],
    "produce_small": ["piece"],
    "produce_medium": ["piece"],
    "produce_large": ["piece"],
    "meat": ["piece", "package"],
    "sauce_condiment": ["bottle", "container", "cup"],
    "piece": ["piece"],
}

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

def has_ingredient_modification_intent(state: SystemState) -> bool:
    """True when the turn needs an actual ingredient-level change — from this
    turn's extraction, a standing profile diet, or the turn classifier itself —
    not just a servings/selection request that scale_servings_node already
    handles deterministically."""
    if state.get("diets") or state.get("excluded_ingredients"):
        return True
    if any(state.get(k) for k in ("target_calories", "target_protein", "target_carbs", "target_fat")):
        return True

    profile_diet = state.get("user_profile", {}).get("diet")
    if profile_diet and profile_diet != "None":
        return True

    action = state.get("turn_action")
    if action != "modify":
        return False

    target_servings = state.get("target_servings")
    if not target_servings:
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

def _passes_semantic_safety_net(query: str, candidate_name: str, threshold: float = 0.45) -> bool:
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

def find_likely_target_indices(user_request: str, current_ingredients: list, threshold: float = 0.65) -> list[int]:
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
            and tok.lemma_ not in REMOVAL_SIGNAL_WORDS and tok.lemma_ not in REDUCTION_SIGNAL_WORDS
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
            and token.lemma_ not in REMOVAL_SIGNAL_WORDS and token.lemma_ not in REDUCTION_SIGNAL_WORDS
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

    return sorted(matched)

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
    """Converts raw grams back into human-readable culinary units."""
    conversions = metadata.get("unit_conversions", {})
    if not conversions:
        display_grams = int(grams) if grams % 1 == 0 else round(grams, 1)
        return f"{name} ({display_grams}g)"

    category = conversions.get("category", "")
    lower_name = name.lower()

    # --- SAFETY OVERRIDE: Prevent liquid/broth misclassification ---
    if any(kw in lower_name for kw in ["broth", "water", "milk", "juice", "stock"]):
        category = "liquid"
    elif any(kw in lower_name for kw in ["sauce", "oil", "vinegar", "syrup"]):
        category = "sauce_condiment"

    # 1. Whole-piece items (Strictly check if category is actually a piece type)
    piece_categories = ["produce_small", "piece", "produce_medium", "produce_large", "meat"]
    if category in piece_categories and "piece" in conversions:
        count = round(grams / conversions["piece"])
        if count > 0:
            return f"{count} {name}"

    # 2. Category-aware unit preference (Restricted to what the category actually allows)
    allowed_units = CATEGORY_UNIT_PREFERENCE.get(category, ["cup", "package"])

    for unit in allowed_units:
        if unit not in conversions or not conversions[unit]:
            continue
        amount = grams / conversions[unit]

        if unit == "cup":
            if amount < 0.125: # Don't use cups for less than 2 tablespoons
                continue
            allow_fine = amount < 1.0
            formatted = _format_fractional_amount(amount, "cup", "cups", name, allow_fine=allow_fine)
            if formatted: return formatted
            continue

        # Prevent double-printing package/box if it's already in the name string
        if unit in lower_name:
            formatted = _format_fractional_amount(amount, "", "", name)
            if formatted: return formatted
            continue

        formatted = _format_fractional_amount(amount, unit, f"{unit}s", name)
        if formatted: return formatted

        continue

    # 3. Spices, herbs, powders measured in tsp / tbsp (Upgraded for tablespoons)
    if category in ["spice", "herb", "powder", "sauce_condiment", "liquid", "oil"] and "cup" in conversions:
        tsp_weight = conversions["cup"] / 48
        total_tsps = round((grams / tsp_weight) * 4) / 4

        if 0 < total_tsps < 12: # Up to 4 tablespoons (12 tsp)
            # If 3 teaspoons or more, cleanly convert to tablespoons
            if total_tsps >= 3 and total_tsps % 3 == 0:
                tbsps = int(total_tsps / 3)
                tbsp_word = "tablespoon" if tbsps == 1 else "tablespoons"
                return f"{tbsps} {tbsp_word} {name}"

            # Format using your culinary fraction snapper for teaspoons
            whole = int(total_tsps)
            rem = total_tsps - whole
            _, frac_str = min(_CULINARY_FRACTIONS, key=lambda pair: abs(pair[0] - rem))

            if frac_str == "1":
                whole += 1
                frac_str = "0"

            # HARD ZERO-CATCH: Do not return anything if it snapped to zero.
            # It will fall through to the raw grams fallback below.
            if not (whole == 0 and frac_str == "0"):
                if frac_str == "0":
                    amount_str = f"{whole}"
                elif whole > 0:
                    amount_str = f"{whole} {frac_str}"
                else:
                    amount_str = frac_str

                tsp_word = "tsp" if whole > 1 or (whole == 1 and frac_str != "0") else "tsp"
                return f"{amount_str} {tsp_word} {name}"

    # 4. Clean Grams Fallback
    display_grams = int(grams) if grams % 1 == 0 else round(grams, 1)
    return f"{name} ({display_grams}g)"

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

    # 1. Direct substitutions
    for entry in (substitution_map or {}).values():
        old_name = (entry.get("old") or "").strip()
        new_name = (entry.get("new") or "").strip()
        if not old_name or not new_name:
            continue
        old_lemmas = _key_lemmas(old_name)
        if not old_lemmas:
            continue
        new_patched = []
        for step in patched:
            doc = nlp(step, disable=["parser", "ner"])
            replaced = step
            for tok in doc:
                if tok.is_alpha and tok.lemma_ in old_lemmas:
                    pattern = re.compile(rf"\b{re.escape(tok.text)}\b", re.IGNORECASE)
                    replaced = pattern.sub(new_name, replaced)
            new_patched.append(replaced)
        patched = new_patched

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
                    
                    # 3. Cleanly remove the targeted phrase and its connecting words
                    clause_pattern = re.compile(
                        rf"[,]?\s*(?:with|and|plus)?\s*\b{re.escape(exact_phrase)}\b[^,.]*", 
                        re.IGNORECASE
                    )
                    cleaned = clause_pattern.sub("", cleaned)

                new_patched.append(cleaned if cleaned.strip() else step)
            else:
                new_patched.append(step)
        patched = new_patched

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
    reply_language: str,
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
            "reply_language": reply_language,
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


def _search_all_option_ingredients(
    strategies_result,
    current_ingredients: list,
    requested_diets: Optional[List[str]],
    recipe_name: str = "N/A",
    rejected_by_query: Optional[dict] = None,
):
    """Batch-search every new_ingredient_query, then run the SAME strict selector
    used at apply-time so 'availability' reflects true selectability, not just
    nonzero search hits. Returns:
      - cache: {query.lower(): raw results} — reused by apply_modification_node
      - availability_by_label: human-readable findings fed to coherence check
      - selection_cache: {query.lower(): resolved best_index or None} — reused
        by apply_modification_node so it doesn't re-judge with a stricter prompt
    """
    rejected_by_query = rejected_by_query or {}
    seen_queries = {}
    for strat in strategies_result.options:
        for mod in strat.modifications:
            if mod.action not in ("add", "substitute") or not mod.new_ingredient_query:
                continue
            key = mod.new_ingredient_query.lower()
            if key in seen_queries:
                continue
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
                f"QUERY {i}: \"{key}\"\nOptions:\n" + "\n".join(
                    f"[{idx}] {r['metadata'].get('NaturalName', r['name'])}" for idx, r in enumerate(res)
                )
                for i, (key, res) in enumerate(pending)
            ])
            batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
                BatchIngredientSelection, method="json_schema", strict=True
            )
            try:
                batch_result = batch_chain.invoke({
                    "recipe_name": recipe_name, "requested_diet": ", ".join(requested_diets or []) or "None",
                    "batched_queries_str": batched_queries_str,
                })
                sel_by_idx = {s.query_index: s for s in batch_result.selections}
                for i, (key, res) in enumerate(pending):
                    sel = sel_by_idx.get(i)
                    if sel is not None and 0 <= sel.best_index < len(res):
                        selection_cache[key] = sel.best_index
                    else:
                        selection_cache[key] = None
            except Exception as e:
                print(f"--- PROPOSE-TIME SELECTION ERROR (fail-open): {e} ---")
                for key, res in pending:
                    selection_cache[key] = None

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
            else:
                lines.append(f'- "{mod.new_ingredient_query}" -> NO MATCH FOUND in database')
        availability_by_label[strat.label] = "\n".join(lines) if lines else "(no new ingredients required for this option)"

    return cache, availability_by_label, selection_cache

def _dedup_strategy_options(options: list, ingredient_search_cache: dict):
    """Collapse strategies that make the identical underlying edit but were phrased
    differently by the LLM (e.g. 'plant-based alternative' vs 'vegetarian binder' for
    the same substitution). Identity is resolved via the DB ingredient each option's
    new_ingredient_query actually matched, not the raw wording, so paraphrases collapse
    even when the exact query text differs. Returns (kept_options, dropped_as_duplicate),
    where dropped_as_duplicate is a list of (strategy, kept_label) tuples.
    """
    def _edit_identity(mod) -> tuple:
        if mod.action in ("add", "substitute") and mod.new_ingredient_query:
            key = mod.new_ingredient_query.strip().lower()
            hits = ingredient_search_cache.get(key) or []
            resolved = hits[0]["metadata"].get("ID") if hits else None
            target = f"id:{resolved}" if resolved is not None else f"q:{key}"
        else:
            target = None
        return (mod.action, mod.old_ingredient_index, target)

    seen = {}
    kept, dropped = [], []
    for strat in options:
        signature = frozenset(_edit_identity(m) for m in strat.modifications)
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
    best = None
    best_score = 0.0
    for r in candidates:
        name = (r.get("RecipeName") or r.get("title") or "").strip()
        if not name:
            continue
        name_l = name.lower()
        if needle == name_l or needle in name_l or name_l in needle:
            return r
        score = SequenceMatcher(None, needle, name_l).ratio()
        if score > best_score:
            best_score = score
            best = r
    if best is not None and best_score >= 0.55:
        return best
    return None


def _criteria_notes(state: SystemState, recipes: list) -> str:
    """Honest diet-tag notes only (no fake nutrition until post-select)."""
    diets = state.get("diets") or []
    profile = state.get("user_profile") or {}
    dietary = profile.get("dietary_restrictions") or []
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

    if phase == "await_selection" and candidates and not has_bound:
        raw = latest_text.strip()
        if len(raw.split()) <= 5:
            resolved_candidate = _resolve_candidate(candidates, raw)
            if resolved_candidate is not None:
                return {
                    "turn_action": "select_recipe",
                    "mode": "detail",
                    "selected_name_or_index": latest_text,
                    "ready_for_rag": True,
                    "clarifying_question": None,
                }

    try:
        chain = turn_decision_prompt | turn_decision_llm
        result = chain.invoke({
            "phase": phase,
            "has_bound_recipe": str(has_bound),
            "candidates_str": _candidates_display(candidates),
            "user_profile_str": str(state.get("user_profile", {})),
            "chat_history": state["messages"][-6:],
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
        if result.ready_for_rag:
            action = "run_basic_rag"
        else:
            action = "gather_more"
    if action == "gather_more" and result.ready_for_rag:
        action = "run_basic_rag"
    if action == "run_basic_rag" and not result.ready_for_rag:
        action = "gather_more"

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
    reply_language = reply_language_from_state(state)

    if action == "discuss":
        chat_history = state["messages"][-7:]
        if bound_name:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{bound_name}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        response = (discuss_prompt | small_llm).invoke({
            "chat_history": chat_history,
            "reply_language": reply_language,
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
            "chat_history": state["messages"][-5:],
            "reply_language": reply_language,
        })
        return {"messages": [response], "phase": "await_selection"}

    response = (gather_prompt | small_llm).invoke({
        "user_profile_str": str(state.get("user_profile", {})),
        "clarifying_question": clarifying or "What would you like to cook?",
        "chat_history": state["messages"][-5:],
        "reply_language": reply_language,
    })
    return {"messages": [response], "phase": "gather"}

def reorder_candidates_node(state: SystemState):
    """Light LLM reorder for ingredient search; keep the full shortlist (no collapse)."""
    print("--- NODE: REORDERING CANDIDATES ---")
    recipes = list(state.get("retrieved_recipes") or [])
    if not recipes:
        return {
            "candidate_recipes": [],
            "retrieved_recipes": [],
            "phase": "await_selection",
        }

    if state.get("search_type") != "title" and len(recipes) > 1:
        options_list = []
        for i, r in enumerate(recipes):
            name = r.get("RecipeName", "")
            raw_ings = r.get("ingredients", [])
            ing_str = ", ".join(raw_ings) if isinstance(raw_ings, list) else str(raw_ings)
            options_list.append(f"[{i}] {name}\n    Ingredients: {ing_str}")
        options_str = "\n\n".join(options_list)
        try:
            chain = recipe_selection_prompt | small_llm.with_structured_output(
                RecipeSelection,
                method="json_schema",
                strict=True,
            )
            selection = chain.invoke({
                "options_str": options_str,
                "user_profile_str": str(state.get("user_profile", {})),
                "chat_history": state["messages"][-3:],
            })
            best_idx = selection.best_index if 0 <= selection.best_index < len(recipes) else 0
            selected = recipes.pop(best_idx)
            recipes.insert(0, selected)
        except Exception as e:
            print(f"--- REORDER WARNING: {e} ---")
            traceback.print_exc()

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
        "reply_language": reply_language,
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

    user_profile_str = str(state.get("user_profile", {}))

    try:
        chain = extraction_prompt | small_llm.with_structured_output(
            RecipeConstraints, method="json_schema", strict=True,
        )
        result = chain.invoke({
            "chat_history": state["messages"][-3:],
            "user_profile_str": user_profile_str
        })
    except Exception as e:
        print(f"--- EXTRACT ERROR: constraint extraction failed ({e}) ---")
        traceback.print_exc()
        fallback_text = (state["messages"][-1].content or "").strip() if state.get("messages") else ""
        result = RecipeConstraints(
            search_query=fallback_text, search_type="ingredients", beverage=None, diets=[],
            excluded_ingredients=None, target_calories=None, target_protein=None,
            target_carbs=None, target_fat=None, target_servings=None,
        )

    print(f"--- SEARCH QUERY: {result.search_query} ---")
    print(f"--- SEARCH TYPE: {result.search_type} ---")
    print(f"--- MACROS: Cal < {result.target_calories} | Pro > {result.target_protein}g ---")

    extracted_diets = list(dict.fromkeys(result.diets or []))  # dedupe, keep order
    raw_extracted_diets = list(extracted_diets)

    if extracted_diets:
        recent_user_text = " ".join(
            str(m.content) for m in state.get("messages", [])[-3:]
            if isinstance(m, HumanMessage)
        ).lower()
        confirmed = [d for d in extracted_diets if _diet_mentioned(d, recent_user_text)]
        dropped = set(extracted_diets) - set(confirmed)
        if dropped:
            print(f"--- DIET GUARD: extractor returned {sorted(dropped)} but not named by user — dropping ---")
        extracted_diets = confirmed

    if not extracted_diets:
        profile_tags = {
            str(tag).strip()
            for tag in ((state.get("user_profile") or {}).get("dietary_restrictions") or [])
            if tag
        }
        extracted_diets = [d for d in DIET_TAG_MAP if d in profile_tags]
        if extracted_diets:
            print(f"--- DIET FALLBACK: using profile diets {extracted_diets} ---")

    return {
        "search_query": result.search_query,
        "search_type": result.search_type,
        "beverage": result.beverage,
        "diets": extracted_diets,
        "diet": extracted_diets[0] if extracted_diets else None,  # legacy mirror
        "raw_extracted_diet": ", ".join(raw_extracted_diets) if raw_extracted_diets else None,
        "excluded_ingredients": result.excluded_ingredients,
        "target_calories": result.target_calories,
        "target_protein": result.target_protein,
        "target_carbs": result.target_carbs,
        "target_fat": result.target_fat,
        "target_servings": result.target_servings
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
    excluded_ingredients = state.get("excluded_ingredients", [])
    past_suggestions = state.get("past_suggestions", [])

    target_calories = state.get("target_calories")
    target_protein = state.get("target_protein")
    target_carbs = state.get("target_carbs")
    target_fat = state.get("target_fat")
    has_macros = any(v is not None for v in (target_calories, target_protein, target_carbs, target_fat))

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

    for i, stage in enumerate(stages):
        call_args = {
            "search_query": query,
            "search_type": search_type,
            "beverage": beverage,
            "diets": stage["diets"],
            "excluded_ingredients": excluded_ingredients,
            "past_suggestions": past_suggestions,
            "user_id": state.get("user_id"),
            "k": 5,
        }
        if stage["macros"]:
            call_args.update({
                "target_calories_max": target_calories,
                "target_protein_min": target_protein,
                "target_carbs_max": target_carbs,
                "target_fat_max": target_fat,
            })

        results = suggest_recipe.invoke(call_args)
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

    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": full_breakdown,
        "total_nutrition": _nutrition_from_per_serving_grams(grand_totals, servings)
    }

def scale_servings_node(state: SystemState):
    print("--- NODE: SCALING SERVINGS ---")

    recipe = state.get("current_recipe", {})
    recipe_servings = recipe.get("estimated_servings", 1)
    target_servings = state.get("target_servings")

    if not target_servings or recipe_servings == target_servings:
        return state

    # Weights stay per person; only recipe total scales with yield.
    ingredients = state.get("current_recipe_ingredients") or []
    grand_totals = {}
    for ing in ingredients:
        for key, value in (ing.get("nutrition") or {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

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

    candidates = []
    if target_cal and current_cal > 0:
        candidates.append(target_cal / current_cal)
    if target_pro and current_pro > 0:
        candidates.append(target_pro / current_pro)
    if target_carbs and current_carbs > 0:
        candidates.append(target_carbs / current_carbs)
    if target_fat and current_fat > 0:
        candidates.append(target_fat / current_fat)

    if not candidates:
        return state

    # Pick the multiplier closest to 1.0 (least disruption to the recipe)
    multiplier = min(candidates, key=lambda x: abs(x - 1.0))
    multiplier = max(0.5, min(multiplier, 2.0))
    print(f"--- FINAL MACRO MULTIPLIER: {round(multiplier, 2)} ---")

    updated_ingredients = []
    grand_totals = {}

    for ing in state["current_recipe_ingredients"]:
        if ing.get("manually_reduced"):
            updated_ingredients.append(ing)

            for key, value in ing.get("nutrition", {}).items():
                if isinstance(value, (int, float)):
                    grand_totals[key] = grand_totals.get(key, 0.0) + value
            continue

        base_metadata = ing.get("base_metadata", {})
        category = base_metadata.get("unit_conversions", {}).get("category", "")
        effective_multiplier = (
            multiplier ** DAMPENING_EXPONENT
            if category in DAMPENED_SCALING_CATEGORIES
            else multiplier
        )
        new_weight = ing["weight_grams"] * effective_multiplier

        new_nutrition = calculate_nutrition(base_metadata, new_weight)
        updated_ingredients.append({
            **ing,
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition,
        })
        for key, value in new_nutrition.items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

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
    requested_diets = [d for d in (state.get("diets") or []) if d and d != "None"]
    latest_user_request = state["messages"][-1].content if state.get("messages") else ""

    if not requested_diets:
        recent_user_text = " ".join(
            str(m.content) for m in state.get("messages", [])[-6:]
            if isinstance(m, HumanMessage)
        ).lower()
        requested_diets = [d for d in DIET_TAG_MAP if _diet_mentioned(d, recent_user_text)]
        diet_source = "recent_user_message_scan" if requested_diets else None
    else:
        diet_source = "extract_constraints"

    if not requested_diets:
        profile_diet = state.get("user_profile", {}).get("diet", "None")
        if profile_diet and profile_diet != "None":
            requested_diets = [profile_diet]
            diet_source = "user_profile_fallback"
        else:
            diet_source = "unresolved"

    ingredient_list_str = "\n".join([
        f"[{idx}] {i.get('display_string') or _shorten_for_prompt(i.get('name') or i.get('natural_name') or 'Unknown')} ({i['weight_grams']}g)"
        for idx, i in enumerate(current_ingredients)
    ])
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})

    likely_target_indices = find_likely_target_indices(latest_user_request, current_ingredients)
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
            name_lower = (ing.get("name") or "").lower()
            is_safe_fundamental = any(safe_word in name_lower for safe_word in SAFE_WORDS)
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

    request_lower_for_intent = latest_user_request.lower()
    _wants_reduction = any(w in request_lower_for_intent for w in REDUCTION_SIGNAL_WORDS)
    _wants_removal = any(w in request_lower_for_intent for w in REMOVAL_SIGNAL_WORDS)
    if _wants_reduction and not _wants_removal:
        detected_intent = "REDUCTION"
    elif _wants_removal and not _wants_reduction:
        detected_intent = "REMOVAL"
    else:
        detected_intent = "AMBIGUOUS — infer from context"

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
    }

def _resolve_modification_choice(options: list, selected):
    """Resolve a chat selection against pending_modification_options by index or fuzzy label match."""
    if not options or selected is None:
        return None
    raw = str(selected).strip()
    if not raw:
        return None
    if raw.isdigit():
        idx = int(raw)
        if 1 <= idx <= len(options):
            return options[idx - 1]
        return None
    needle = raw.lower()
    best, best_score = None, 0.0
    for opt in options:
        label_l = (opt.get("label") or "").lower()
        if needle == label_l or needle in label_l or label_l in needle:
            return opt
        score = SequenceMatcher(None, needle, label_l).ratio()
        if score > best_score:
            best_score, best = score, opt
    return best if best_score >= 0.5 else None

def propose_modifications_node(state: SystemState):
    print("--- NODE: PROPOSING MODIFICATION STRATEGIES ---")

    retry_count = state.get("modification_retry_count", 0) or 0
    if state.get("validation_passed") is False:
        retry_count += 1

    ctx = _modification_context(state, force_recompute=True)
    current_ingredients = ctx["current_ingredients"]

    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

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
        "target_calories": state.get("target_calories", "N/A"),
        "target_protein": state.get("target_protein", "N/A"),
        "target_carbs": state.get("target_carbs", "N/A"),
        "current_calories": ctx["current_nutri"].get("Calories (kcal)", 0),
        "current_protein": ctx["current_nutri"].get("Protein (g)", 0),
        "current_carbs": ctx["current_nutri"].get("Carbohydrates (g)", 0),
        "resolved_modification_diet": f"{ctx['requested_diet']} (via {ctx['diet_source']})",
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
    rejected_by_query = state.get("rejected_ingredient_ids", {}) or {}
    ingredient_search_cache, availability_by_label, selection_cache = _search_all_option_ingredients(
        strategies_result, current_ingredients, ctx["requested_diets"], ctx["recipe_name"], rejected_by_query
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
    batch_inputs = []

    for strat in strategies_result.options:
        mods_str = "\n".join([
            f"- {m.action} idx={m.old_ingredient_index} target={m.ingredient_name or m.new_ingredient_query} (~{m.estimated_grams}g)"
            for m in strat.modifications
        ]) or "(no concrete changes listed)"

        batch_inputs.append({
            **common_vars,
            "strategy_label": strat.label,
            "strategy_rationale": strat.rationale,
            "strategy_modifications_str": mods_str,
            "ingredient_availability_str": availability_by_label.get(strat.label, "(none)"),
        })

    try:
        coherence_chain = modification_coherence_prompt | intent_llm_base.with_structured_output(
            ModificationCoherenceCheck, method="json_schema", strict=True
        )
        coherence_results = coherence_chain.batch(batch_inputs)
    except Exception as e:
        print(f"--- COHERENCE BATCH ERROR (fail-open): {e} ---")
        coherence_results = [ModificationCoherenceCheck(is_coherent=True, issue=None)] * len(strategies_result.options)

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
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- None of the proposed changes passed a coherence/availability check. Try rephrasing the request.",
            "proposed_modification_options": [],
            "dropped_modification_options": dropped_options,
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
    reply_language = reply_language_from_state(state)

    lines = [f"{i}. {o['label']} — {o['rationale']}" for i, o in enumerate(options, start=1)]
    options_str = "\n".join(lines)

    response = (modification_options_reply_prompt | small_llm).invoke({
        "options_str": options_str,
        "reply_language": reply_language,
    })
    return {"messages": [response], "phase": "await_modification_selection"}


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
    violator_indices = set(ctx["violator_indices"])  # convert back to set for fast lookup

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

    # --- SAFETY NET: identify diet violators the chosen strategy missed ---
    missed_violators = []
    for v_idx in violator_indices:
        existing = mods_by_index.get(v_idx)
        if existing is None or existing.action not in ("remove", "substitute"):
            missed_violators.append(v_idx)

    ingredient_search_cache = ctx.get("ingredient_search_cache", {}) or {}
    rejected_by_query = state.get("rejected_ingredient_ids", {}) or {}

    # --- SEARCH 1: violator substitutes only (must run first — the safety net's
    # decisions feed into what candidate_mods looks like below) ---
    violator_queries = []
    violator_exclude_ids = []
    violator_query_meta = []  # (v_idx, ing_name, query)
    for v_idx in missed_violators:
        ing = current_ingredients[v_idx]
        ing_name = ing.get("display_string") or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
        query = f"alternative to {ing_name}"
        violator_queries.append(query)
        violator_exclude_ids.append(ing.get("base_metadata", {}).get("ID"))
        violator_query_meta.append((v_idx, ing_name, query))

    violator_results = []
    if violator_queries:
        print(f"--- VIOLATOR SAFETY-NET SEARCH: {len(violator_queries)} query(ies) ---")
        violator_results = search_ingredient_hybrid_batch.invoke({
            "queries": violator_queries, "diets": requested_diets, "k": 7, "exclude_ids": violator_exclude_ids,
        })

    for (v_idx, ing_name, query), sub_results in zip(violator_query_meta, violator_results):
        if sub_results:
            mods_by_index[v_idx] = SingleModification(
                action="substitute",
                old_ingredient_index=v_idx,
                ingredient_name=ing_name,
                new_ingredient_query=query,
                estimated_grams=current_ingredients[v_idx].get("weight_grams", 0),
            )
            # seed the cache so the add/sub search below reuses these results
            ingredient_search_cache[query.lower()] = sub_results
        else:
            print(f"--- SAFETY NET: no substitute found for '{ing_name}', leaving as-is — validate_recipe_node will reject ---")

    # --- candidate_mods now correctly includes the safety-net substitutions ---
    plain_adds = [mod for mod in mod_result.modifications if mod.action == "add" and mod.new_ingredient_query]
    indexed_substitutes = [mod for mod in mods_by_index.values() if mod.action == "substitute" and mod.new_ingredient_query]
    candidate_mods = _dedup_candidate_mods(plain_adds + indexed_substitutes)

    # --- SEARCH 2: adds + substitutes (cache-aware — skips anything already
    # resolved at propose-time OR by the violator search above) ---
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
                removed_raw_phrases.append(ing.get("display_string") or ing.get("name"))
                updated_ingredients.append(None)   # placeholder — filled in during pass 2
                substitute_slot_by_index[idx] = len(updated_ingredients) - 1
                continue
            elif mod.action == "reduce":
                if idx in substitute_indices:
                    continue
                mod.new_ingredient_query = None
                original_weight = ing["weight_grams"]
                proposed_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                new_weight = min(proposed_weight, original_weight * 0.95)
                ing_copy = ing.copy()
                ing_copy["weight_grams"] = round(new_weight, 1)
                ing_copy["is_modified"] = True
                ing_copy["nutrition"] = calculate_nutrition(ing_copy.get("base_metadata", {}), ing_copy["weight_grams"])
                ing_copy["manually_reduced"] = True
                ing_copy["reduction_multiplier"] = new_weight / original_weight if original_weight > 0 else 1.0
                reduced_name = ing_copy.get("display_string") or ing_copy.get("natural_name") or ing_copy.get("name")
                applied_mods.append(f"- Reduced: {reduced_name} from {original_weight}g to {ing_copy['weight_grams']}g")
                updated_ingredients.append(ing_copy)
        else:
            updated_ingredients.append(ing.copy())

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
            f"[{idx}] {res['metadata'].get('NaturalName', res['name'])}" for idx, res in enumerate(valid_results)
        ])
        pending.append({"mod": mod, "valid_results": valid_results, "options_str": options_str})

    sel_by_query_index = {}
    resolved_ingredient_index = {}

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
                "recipe_name": recipe_name, "requested_diet": ctx["requested_diet"], "batched_queries_str": batched_queries_str,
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
            mod.estimated_grams = final_grams

            alt_names = [
                r["metadata"].get("NaturalName", r["name"]) for i, r in enumerate(valid_results) if i != sel_idx
            ][:2]
            alt_str = f" (other options I found: {', '.join(alt_names)})" if alt_names else ""

            if mod.action == "substitute":
                if mod.old_ingredient_index is not None and 0 <= mod.old_ingredient_index < len(current_ingredients):
                    old_ing = current_ingredients[mod.old_ingredient_index]
                    old_name = old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name")
                    new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                    applied_mods.append(f"- Substituted: {old_name} with {new_name} ({mod.estimated_grams}g){alt_str}")
                    substitution_map.setdefault(str(mod.old_ingredient_index), {"old": old_name})["new"] = new_name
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
        chat_history = state["messages"][-7:]
        current_recipe = state.get("current_recipe")
        if current_recipe:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{current_recipe.get('RecipeName')}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        discuss_chain = discuss_prompt | small_llm
        response = discuss_chain.invoke({
            "chat_history": chat_history,
            "reply_language": reply_language,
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
    original_ingredient_list_str = "\n".join([f"- {ing}" for ing in raw_ingredients])

    search_type = state.get("search_type", "title")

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
                    "reply_language": reply_language,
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
                formatted_string = format_culinary_amount(name, ing['weight_grams'], meta)
                updated_db_ingredients_list.append(f"- {formatted_string}")
            elif ing.get("is_scaled") or ing.get("manually_reduced"):
                original_display = ing.get('display_string', ing.get('natural_name', ing.get('name')))
                # Grab scaling multiplier or reduction multiplier safely
                multiplier = ing.get("scaling_multiplier") or ing.get("reduction_multiplier") or 1.0

                final_display = original_display

                if multiplier != 1.0:
                    match = re.match(r'^([\d\s\/\.]+)\s+(.*)', original_display.strip())
                    if match:
                        qty_str = match.group(1).strip()
                        rest = match.group(2)
                        try:
                            val = float(sum(fractions.Fraction(s) for s in qty_str.split()))
                            new_val = val * multiplier
                            
                            whole = int(new_val)
                            rem = new_val - whole
                            _, frac_str = min(_CULINARY_FRACTIONS, key=lambda pair: abs(pair[0] - rem))
                            
                            if frac_str == "1":
                                whole += 1
                                frac_str = "0"
                                
                            if whole == 0 and frac_str == "0":
                                new_qty = "A pinch of"
                            else:
                                if frac_str == "0":
                                    new_qty = f"{whole}"
                                elif whole > 0:
                                    new_qty = f"{whole} {frac_str}"
                                else:
                                    new_qty = frac_str
                                    
                            final_display = f"{new_qty} {rest}"
                        except Exception:
                            pass # Keeps original text if fraction math fails
                
                suffix = " (Reduced)" if ing.get("manually_reduced") else ""
                updated_db_ingredients_list.append(f"- {final_display}{suffix}")
            else:
                display = ing.get('display_string', ing.get('natural_name', ing.get('name')))
                updated_db_ingredients_list.append(f"- {display}")
        final_user_ingredients = "\n".join(updated_db_ingredients_list)

        raw_phrases_list = state.get("removed_raw_phrases", [])
        removed_names_str = ", ".join(raw_phrases_list) if raw_phrases_list else "None"
        substitution_map_str = "\n".join([
            f"- '{value['old']}' -> '{value['new']}'"
            for value in state.get("substitution_map", {}).values()
        ])

        steps_chain = modification_steps_prompt | small_llm.with_structured_output(
            RecipeSteps,
            method="json_schema",
            strict=True,
        )

        steps_response = steps_chain.invoke({
            "recipe_name": recipe_name,
            "original_ingredient_list": original_ingredient_list_str,
            "updated_db_ingredients": final_user_ingredients,
            "removed_names_str": removed_names_str,
            "applied_modifications_str": applied_mods_str,
            "substitution_map": substitution_map_str,
            "instruction_str": instruction_str,
            "reply_language": reply_language,
        })

        if len(steps_response.ingredients or []) != len(current_ingredients):
            print(
                f"--- STEPS: ingredient count mismatch (LLM={len(steps_response.ingredients or [])}, "
                f"actual={len(current_ingredients)}) — discarding LLM ingredient list ---"
            )
            steps_response.ingredients = []

        # 1. Deterministic pass — cheap, catches direct named mentions
        current_names = [ing.get("name", "") for ing in current_ingredients]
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
                steps_response.steps, ambiguous, reply_language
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

    elif search_type == "ingredients" and mode != "detail":
        chain = generation_prompt_ingredients | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": current_recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "target_calories": state.get("target_calories"),
            "target_protein": state.get("target_protein"),
            "target_carbs": state.get("target_carbs"),
            "validation_passed": state.get("validation_passed", True),
            "validation_feedback": state.get("validation_feedback", "None"),
            "chat_history": state["messages"][-5:],
            "reply_language": reply_language,
        })

    else:
        chain = generation_prompt_title | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "recipe_id": current_recipe.get("recipe_id", ""),
            "servings": current_recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "target_calories": state.get("target_calories"),
            "target_protein": state.get("target_protein"),
            "target_carbs": state.get("target_carbs"),
            "validation_passed": state.get("validation_passed", True),
            "validation_feedback": state.get("validation_feedback", "None"),
            "chat_history": state["messages"][-5:],
            "reply_language": reply_language,
        })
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
    active_diets = state.get("diets") or (
        [state.get("user_profile", {}).get("diet")] if state.get("user_profile", {}).get("diet") else []
    )
    active_diets = [d for d in active_diets if d and d != "None"]

    deterministic_errors = []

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
            name_lower = (ing.get("name") or "").lower()
            is_safe_fundamental = any(safe_word in name_lower for safe_word in SAFE_WORDS)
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