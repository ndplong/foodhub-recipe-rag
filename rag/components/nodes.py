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
    rejection_prompt,
)
from config import INGREDIENT_COLLECTION_NAME
from .language import (
    is_vietnamese,
    reply_language_from_state,
)
import re
from difflib import SequenceMatcher
import numpy as np
import fractions

DIET_RULES_MAP = {
    "Vegan": "- Compliant: Plant-based foods, fruits, vegetables, grains, legumes, nuts, seeds, mushrooms, vegetable oils, water, dry spices.\n- VIOLATIONS: Animal meats, poultry, fish, seafood, dairy (milk, butter, cheese, cream, yogurt), eggs, honey, gelatin, lard.",
    "Vegetarian": "- Compliant: Plant-based foods, grains, nuts, seeds, dairy, eggs, honey.\n- VIOLATIONS: Land meats, poultry, fish, seafood, gelatin, lard, meat-based broths.",
    "Pescetarian": "- Compliant: Plant-based foods, dairy, eggs, fish, shellfish, seafood.\n- VIOLATIONS: Land animal meats (beef, pork, lamb), poultry (chicken, turkey).",
    "Gluten Free": "- Compliant: Rice, corn, potatoes, quinoa, meats, fish, eggs, dairy, fruits, vegetables, pure oils.\n- VIOLATIONS: Wheat, barley, rye, traditional pasta, bread, flour, soy sauce (unless GF), seitan, breading.",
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
    "oil": ["cup", "bottle"],
    "spice": ["cup"],
    "herb": ["cup"],
    "wrapper": ["package"],
    "powder": ["cup", "container"],
    "produce_small": ["piece"],
    "produce_medium": ["piece"],
    "produce_large": ["piece"],
    "meat": ["piece", "package"], 
    "sauce_condiment": ["cup", "bottle", "container"],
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

def strip_quantity(display_str: str) -> str:
    """Strips leading numbers, fractions, common culinary units, and any leading
    parenthetical size descriptor (e.g. '(16 ounce)') from the original string."""
    pattern = (
        r'^[\d\s\/\.\-]+'
        r'(?:\([^)]*\)\s*)?'
        r'(?:cups?|tbsp|tsp|oz|ounces?|grams?|g|slices?|lbs?|pounds?|pieces?|package|packages?|can|cans?|medium|large|small)?\s+'
    )
    return re.sub(pattern, '', display_str, flags=re.IGNORECASE).capitalize()

def _shorten_for_prompt(name: str) -> str:
        parts = name.split(",")
        if len(parts) > 2:
            return ", ".join(part.strip() for part in parts[:2])
        return name.strip()

def find_likely_target_indices(user_request: str, current_ingredients: list, threshold: float = 0.65) -> list[int]:
    """Semantic match using spaCy noun extraction + BGE-M3 embeddings (batched)."""
    if not user_request or not current_ingredients:
        return []

    # 1. Use spaCy to strip conversational filler and extract ONLY the nouns
    req_doc = nlp(user_request.lower())
    extracted_nouns = []

    for token in req_doc:
        if token.pos_ in ("NOUN", "PROPN") and token.is_alpha:
            if token.lemma_ not in GENERIC_INGREDIENT_WORDS and token.lemma_ not in REMOVAL_SIGNAL_WORDS and token.lemma_ not in REDUCTION_SIGNAL_WORDS:
                extracted_nouns.append(token.text)

    clean_target = " ".join(extracted_nouns) if extracted_nouns else user_request.lower()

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

    # 3. Single batched encode call: target + all ingredient names together
    batch_texts = [clean_target] + names
    encoded = embedding_model.encode(batch_texts, return_dense=True, return_sparse=False, return_colbert_vecs=False)
    vecs = encoded['dense_vecs']

    req_vec = vecs[0]
    req_norm = np.linalg.norm(req_vec)
    if req_norm == 0:
        return []

    ing_vecs = vecs[1:]
    matches = []

    # 4. Vectorized cosine similarity against all ingredients at once
    ing_norms = np.linalg.norm(ing_vecs, axis=1)
    valid_mask = ing_norms > 0
    similarities = np.zeros(len(ing_vecs))
    similarities[valid_mask] = (ing_vecs[valid_mask] @ req_vec) / (ing_norms[valid_mask] * req_norm)

    for i, sim in enumerate(similarities):
        if sim >= threshold:
            matches.append(idx_map[i])

    return matches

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
    if frac_str == "0":
        amount_str = f"{whole}"
    elif whole > 0:
        amount_str = f"{whole} {frac_str}"
    else:
        amount_str = frac_str
    
    # Handle empty unit words (like when the unit is already embedded in the ingredient name)
    if not unit_word:
        return f"{amount_str} {name}".replace("  ", " ").strip()
        
    word = unit_word_plural if (whole > 1 or (whole == 1 and frac_str != "0")) else unit_word
    return f"{amount_str} {word} {name}".replace("  ", " ").strip()

def format_culinary_amount(name: str, grams: float, metadata: dict) -> str:
    """Converts raw grams back into human-readable culinary units safely."""
    conversions = metadata.get("unit_conversions", {})
    
    # 1. Clean awkward descriptive clutter from the name (Cosmetic Fix)
    cleaned_name = re.sub(r'^(dry|raw|fresh|cooked|frozen)\s+', '', name, flags=re.IGNORECASE).strip()

    if not conversions:
        display_grams = int(grams) if grams % 1 == 0 else round(grams, 1)
        return f"{cleaned_name} ({display_grams}g)"

    category = conversions.get("category", "")
    lower_name = cleaned_name.lower()

    # --- SAFETY OVERRIDE: Prevent liquid/broth misclassification ---
    if any(kw in lower_name for kw in ["broth", "water", "milk", "juice", "stock"]):
        category = "liquid"
    elif any(kw in lower_name for kw in ["sauce", "oil", "vinegar", "syrup"]):
        category = "sauce_condiment"

    # 2. Whole-piece items (Strictly check if category is actually a piece type)
    piece_categories = ["produce_small", "piece", "produce_medium", "produce_large", "meat"]
    if category in piece_categories and "piece" in conversions:
        count = round(grams / conversions["piece"])
        if count > 0:
            return f"{count} {cleaned_name}"

    # 3. Category-aware unit preference
    allowed_units = CATEGORY_UNIT_PREFERENCE.get(category, ["cup", "package"])
    
    for unit in allowed_units:
        if unit not in conversions or not conversions[unit]:
            continue
        amount = grams / conversions[unit]
        if amount < 0.1:
            continue
        if unit == "cup":
            if amount < 0.125: # Don't use cups for less than 2 tablespoons
                continue
            # For multi-cup liquids, restrict to clean quarters/halves
            allow_fine = amount < 1.0 
            return _format_fractional_amount(amount, "cup", "cups", cleaned_name, allow_fine=allow_fine)
        
        # Fix the unit wiping bug! Remove the unit from the name, keep the unit word for formatting.
        if unit in lower_name:
            cleaned_name = re.sub(rf'\b{unit}\b', '', cleaned_name, flags=re.IGNORECASE).strip()
            cleaned_name = re.sub(r'\s+', ' ', cleaned_name)
            
        return _format_fractional_amount(amount, unit, f"{unit}s", cleaned_name)

    # 4. Spices, herbs, powders measured in tsp / tbsp
    if category in ["spice", "herb", "powder"] and "cup" in conversions:
        tsp_weight = conversions["cup"] / 48
        total_tsps = round((grams / tsp_weight) * 4) / 4
        
        if 0 < total_tsps < 12: # Up to 4 tablespoons (12 tsp)
            if total_tsps >= 3 and total_tsps % 3 == 0:
                tbsps = int(total_tsps / 3)
                tbsp_word = "tablespoon" if tbsps == 1 else "tablespoons"
                return f"{tbsps} {tbsp_word} {cleaned_name}"
            
            # Format using your culinary fraction snapper for teaspoons
            whole = int(total_tsps)
            rem = total_tsps - whole
            _, frac_str = min(_CULINARY_FRACTIONS, key=lambda pair: abs(pair[0] - rem))
            
            if frac_str == "1":
                whole += 1
                frac_str = "0"
                
            if frac_str == "0":
                amount_str = f"{whole}"
            elif whole > 0:
                amount_str = f"{whole} {frac_str}"
            else:
                amount_str = frac_str
                
            tsp_word = "tsp" if whole > 1 or (whole == 1 and frac_str != "0") else "tsp"
            return f"{amount_str} {tsp_word} {cleaned_name}"

    # 5. Clean Grams Fallback
    display_grams = int(grams) if grams % 1 == 0 else round(grams, 1)
    return f"{cleaned_name} ({display_grams}g)"

def _find_stale_references(steps: list[str], removed_raw_phrases: list[str], current_names: list[str]) -> list[str]:
    """Deterministically flag steps that still mention an ingredient that was removed/substituted out."""
    current_blob = " ".join(n.lower() for n in current_names if n)
    issues = []
    for phrase in removed_raw_phrases or []:
        if not phrase:
            continue
        core = re.sub(r"[\d/.\-]+", "", phrase).split(",")[0].strip().lower()
        for word in [w for w in core.split() if len(w) > 3]:
            if word in current_blob:
                continue
            for i, step in enumerate(steps):
                if re.search(rf"\b{re.escape(word)}\b", step.lower()):
                    issues.append(f'Step {i+1} still says "{word}" — but it was removed ({phrase}).')
    return issues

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
    diet = state.get("diet")
    profile = state.get("user_profile") or {}
    dietary = profile.get("dietary_restrictions") or []
    notes = []
    if diet:
        notes.append(f"Requested diet filter: {diet}")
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

    if diet and recipes:
        tag = DIET_TAG_MAP.get(diet)
        if tag:
            short = []
            for r in recipes:
                tags = r.get("dietary_restrictions") or []
                name = r.get("RecipeName") or "Untitled"
                if tag not in tags:
                    short.append(name)
            if short:
                notes.append(
                    f"These dishes may not already carry the '{diet}' tag and may need edits after selection: "
                    + ", ".join(short)
                )
            else:
                notes.append(f"All listed dishes carry the '{diet}' dietary tag in metadata.")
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
        resolved_option = _resolve_modification_choice(
            state["pending_modification_options"], latest_text
        )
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

    chain = turn_decision_prompt | turn_decision_llm
    result = chain.invoke({
        "phase": phase,
        "has_bound_recipe": str(has_bound),
        "candidates_str": _candidates_display(candidates),
        "user_profile_str": str(state.get("user_profile", {})),
        "chat_history": state["messages"][-6:],
    })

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

    updates = {
        "turn_action": action,
        "ready_for_rag": result.ready_for_rag,
        "selected_name_or_index": result.selected_name_or_index,
        "clarifying_question": result.clarifying_question,
        "mode": mode,
    }

    if action == "new_search":
        updates.update({
            "candidate_recipes": [],
            "current_recipe": {},
            "current_recipe_ingredients": [],
            "total_nutrition": {},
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
    selected = _resolve_candidate(candidates, state.get("selected_name_or_index"))

    # modify with already-bound recipe and no new selection
    if (
        selected is None
        and state.get("turn_action") == "modify"
        and state.get("current_recipe")
    ):
        recipe = state["current_recipe"]
        return {
            "retrieved_recipes": [recipe],
            "mode": "modify",
            "phase": "modify",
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
    }


def extract_constraints_node(state: SystemState):
    print("--- NODE: EXTRACTING CONSTRAINTS ---")
    
    user_profile_str = str(state.get("user_profile", {}))
    
    chain = extraction_prompt | small_llm.with_structured_output(
        RecipeConstraints,
        method="json_schema",
        strict=True,
    )
    result = chain.invoke({
        "chat_history": state["messages"][-3:],
        "user_profile_str": user_profile_str
    })
    
    print(f"--- SEARCH QUERY: {result.search_query} ---")
    print(f"--- SEARCH TYPE: {result.search_type} ---")
    print(f"--- MACROS: Cal < {result.target_calories} | Pro > {result.target_protein}g ---")

    extracted_diet = result.diet
    if extracted_diet and extracted_diet != "None":
        recent_user_text = " ".join(
            str(m.content) for m in state.get("messages", [])[-3:]
            if isinstance(m, HumanMessage)
        ).lower().replace("-", " ")
        if extracted_diet.lower() not in recent_user_text:
            print(f"--- DIET GUARD: extractor returned '{extracted_diet}' but it wasn't named by the user — dropping ---")
            extracted_diet = None
    
    return {
        "search_query": result.search_query,
        "search_type": result.search_type,
        "beverage": result.beverage,
        "diet": extracted_diet,
        "excluded_ingredients": result.excluded_ingredients,
        "target_calories": result.target_calories,
        "target_protein": result.target_protein,
        "target_carbs": result.target_carbs,
        "target_fat": result.target_fat,
        "target_servings": result.target_servings
    }
    
def retrieve_recipes_node(state: dict):
    """Executes a semantic search in Qdrant applying the extracted filters with cross-encoder reranking."""
    
    print("--- RETRIEVING RECIPES ---")

    query = state.get("search_query", "")
    search_type = state.get("search_type", "title")
    beverage = state.get("beverage", None)
    diet = state.get('diet', None)
    excluded_ingredients = state.get("excluded_ingredients", [])
    past_suggestions = state.get("past_suggestions", [])
    
    results = suggest_recipe.invoke({
        "search_query": query,
        "search_type": search_type,
        "beverage": beverage,
        "diet": diet,
        "excluded_ingredients": excluded_ingredients,
        "past_suggestions": past_suggestions,
        "user_id": state.get("user_id"),
        "k": 5, 
    })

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
    }

def select_recipe_node(state: SystemState):
    """Legacy name — reorders candidates without collapsing to one recipe."""
    return reorder_candidates_node(state)

def calculate_nutrition_node(state: SystemState):
    """
    1. Extracts recipe metadata.
    2. Uses LLM to estimate ALL ingredient weights based on instructions.
    3. Fetches nutrition and calculates totals.
    """

    print("--- NODE: INITIALIZING NUTRITION Calculation ---")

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
    servings = recipe.get("estimated_servings", 1)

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

    # 3. Calculate based on the grams provided in the recipe metadata
    original_strings = recipe.get("ingredients", [])
    for i, ing_data in enumerate(mapped_ingredients):
        ing_id = ing_data.get("mapped_id")
        grams = ing_data.get("grams_per_serving", 0)

        if ing_id in db_ingredients:
            payload = db_ingredients[ing_id]
            calc_nutri = calculate_nutrition(payload, float(grams))
            orig_string = original_strings[i] if i < len(original_strings) else payload.get("Name")
            full_breakdown.append({
                "name": payload.get("Name"),
                "display_string": orig_string,
                "is_modified": False,
                "weight_grams": grams,
                "nutrition": calc_nutri,
                "base_metadata": payload
            })

            for key, value in calc_nutri.items():
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    # 4. Add 'Per Serving' stats using the new 'estimated_servings' metadata
    final_totals = {
        "total": {k: round(v, 2) for k, v in grand_totals.items()},
        "per_serving": {k: round(v / servings, 2) for k, v in grand_totals.items()}
    }

    # print("final totals: ", final_totals)

    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": full_breakdown,
        "total_nutrition": final_totals
    }

def scale_servings_node(state: SystemState):
    print("--- NODE: SCALING SERVINGS ---")
    
    recipe = state.get("current_recipe", {})
    recipe_servings = recipe.get("estimated_servings", 1)
    target_servings = state.get("target_servings")
    
    if not target_servings or recipe_servings == target_servings:
        return state
        
    multiplier = target_servings / recipe_servings
    print(f"--- SERVING MULTIPLIER: {round(multiplier, 2)} ---")
    
    updated_ingredients = []
    grand_totals = {}
    
    for ing in state["current_recipe_ingredients"]:
        new_weight = ing["weight_grams"] * multiplier
        new_nutrition = calculate_nutrition(ing["base_metadata"], new_weight)
        updated_ingredients.append({
            **ing,
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition,
        })
        for key, value in new_nutrition.items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    final_totals = {
        "total": {k: round(v, 2) for k, v in grand_totals.items()},
        "per_serving": state["total_nutrition"]["per_serving"]
    }

    recipe["estimated_servings"] = target_servings

    return {
        "current_recipe": recipe,
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": final_totals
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

        new_weight = ing["weight_grams"] * multiplier
        
        base_metadata = ing.get("base_metadata", {})
        
        new_nutrition = calculate_nutrition(base_metadata, new_weight)
        updated_ingredients.append({
            **ing,
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition,
        })
        for key, value in new_nutrition.items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    servings = state.get("current_recipe", {}).get("estimated_servings", 1)
    final_totals = {
        "total": {k: round(v, 2) for k, v in grand_totals.items()},
        "per_serving": {k: round(v / servings, 2) for k, v in grand_totals.items()}
    }

    return {
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": final_totals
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
    requested_diet = state.get("diet")
    latest_user_request = state["messages"][-1].content if state.get("messages") else ""

    if not requested_diet or requested_diet == "None":
        recent_user_text = " ".join(
            str(m.content) for m in state.get("messages", [])[-6:]
            if isinstance(m, HumanMessage)
        ).lower().replace("-", " ")
        for diet_key in DIET_TAG_MAP:
            if diet_key.lower() in recent_user_text:
                requested_diet = diet_key
                diet_source = "recent_user_message_scan"
                break
        else:
            diet_source = None
    else:
        diet_source = "extract_constraints"

    if not requested_diet or requested_diet == "None":
        requested_diet = state.get("user_profile", {}).get("diet", "None")
        diet_source = "user_profile_fallback" if requested_diet != "None" else "unresolved"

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
    if requested_diet and requested_diet != "None":
        required_tag = DIET_TAG_MAP.get(requested_diet)
        if required_tag:
            for idx, ing in enumerate(current_ingredients):
                tags = ing.get("base_metadata", {}).get("dietary_tags", [])
                name_lower = (ing.get("name") or "").lower()
                is_safe_fundamental = any(safe_word in name_lower for safe_word in SAFE_WORDS)
                if required_tag not in tags and not is_safe_fundamental:
                    known_violators.append(f"[{idx}] {ing.get('natural_name', ing.get('name'))}")
                    violator_indices.add(idx)
        violators_str = "\n".join(known_violators) if known_violators else "None explicitly detected by the database."
    else:
        violators_str = "None. No strict diet requested."

    active_diet_rules = DIET_RULES_MAP.get(
        requested_diet,
        "- No strict standard dietary restrictions specified. Base adjustments purely on the user request."
    )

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
        "requested_diet": requested_diet,
        "latest_user_request": latest_user_request,
        "ingredient_list_str": ingredient_list_str,
        "current_nutri": current_nutri,
        "likely_targets_str": likely_targets_str,
        "violators_str": violators_str,
        "violator_indices": list(violator_indices), # JSON serialization requires a list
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
    
    # FORCE RECOMPUTE: This is a fresh modification request
    ctx = _modification_context(state, force_recompute=True)
    current_ingredients = ctx["current_ingredients"]
    
    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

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
    }

    try:
        strategies_chain = modification_strategies_prompt | intent_llm_base.with_structured_output(
            ModificationStrategyOptions, method="json_schema", strict=True
        )
        strategies_result = strategies_chain.invoke(common_vars)
    except Exception as e:
        print(f"--- PROPOSE ERROR: strategy generation failed ({e}) ---")
        return {
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- Couldn't come up with modification options. Try a simpler or more specific request.",
            "propose_failed": True,
        }

    validated_options = []
    dropped_options = []
    
    # 1. Prepare batch inputs for coherence checks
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
        })

    # 2. Execute all coherence checks in parallel
    try:
        coherence_chain = modification_coherence_prompt | intent_llm_base.with_structured_output(
            ModificationCoherenceCheck, method="json_schema", strict=True
        )
        coherence_results = coherence_chain.batch(batch_inputs)
    except Exception as e:
        print(f"--- COHERENCE BATCH ERROR (fail-open): {e} ---")
        coherence_results = [ModificationCoherenceCheck(is_coherent=True, issue=None)] * len(strategies_result.options)

    # 3. Process the results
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

    if not validated_options:
        return {
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- None of the proposed changes passed a coherence check for this diet/target. Try rephrasing the request.",
            "proposed_modification_options": [],
            "dropped_modification_options": dropped_options,
            "propose_failed": True,
        }

    if len(validated_options) == 1:
        print(f"--- PROPOSE: single unambiguous option ('{validated_options[0]['label']}'), auto-applying ---")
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
    requested_diet = ctx["requested_diet"]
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

    substitution_map = {}
    for mod in mod_result.modifications:
        if mod.action == "substitute" and mod.old_ingredient_index is not None:
            old_ing = current_ingredients[mod.old_ingredient_index]
            substitution_map[str(mod.old_ingredient_index)] = {
                "old": old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name"),
                "new": mod.new_ingredient_query,
            }

    updated_ingredients = []
    applied_mods = []
    removed_raw_phrases = []
    failed_searches = []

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

    # --- BUILD ONE COMBINED BATCH: violator substitutes + plain adds/substitutes ---
    combined_queries = []
    combined_exclude_ids = []

    # Section 1: missed violators
    violator_query_meta = []  # (v_idx, ing_name, query)
    for v_idx in missed_violators:
        ing = current_ingredients[v_idx]
        ing_name = ing.get("display_string") or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
        query = f"alternative to {ing_name}"
        combined_queries.append(query)
        combined_exclude_ids.append(ing.get("base_metadata", {}).get("ID"))
        violator_query_meta.append((v_idx, ing_name, query))

    violator_count = len(combined_queries)

    # Section 2: plain adds + indexed substitutes (resolved after processing removals/reductions below,
    # but the ingredient list itself is fixed, so we can compute the candidate mods up front)
    plain_adds = [mod for mod in mod_result.modifications if mod.action == "add" and mod.new_ingredient_query]
    indexed_substitutes = [mod for mod in mods_by_index.values() if mod.action == "substitute" and mod.new_ingredient_query]
    candidate_mods = plain_adds + indexed_substitutes

    for mod in candidate_mods:
        combined_queries.append(mod.new_ingredient_query)
        if mod.action == "substitute" and mod.old_ingredient_index is not None:
            old_ing = current_ingredients[mod.old_ingredient_index]
            combined_exclude_ids.append(old_ing.get("base_metadata", {}).get("ID"))
        else:
            combined_exclude_ids.append(None)

    combined_results = []
    if combined_queries:
        print(f"--- COMBINED BATCH SEARCH: {violator_count} violator + {len(candidate_mods)} add/sub queries in ONE round-trip ---")
        combined_results = search_ingredient_hybrid_batch.invoke({
            "queries": combined_queries, "diet": requested_diet, "k": 7, "exclude_ids": combined_exclude_ids,
        })

    violator_results = combined_results[:violator_count]
    addsub_results = combined_results[violator_count:]

    # --- APPLY VIOLATOR SAFETY NET RESULTS ---
    for (v_idx, ing_name, query), sub_results in zip(violator_query_meta, violator_results):
        if sub_results:
            mods_by_index[v_idx] = SingleModification(
                action="substitute",
                old_ingredient_index=v_idx,
                ingredient_name=ing_name,
                new_ingredient_query=query,
                estimated_grams=current_ingredients[v_idx].get("weight_grams", 0),
            )
            substitution_map[str(v_idx)] = {"old": ing_name, "new": query}
        else:
            print(f"--- SAFETY NET: no substitute found for '{ing_name}', leaving as-is — validate_recipe_node will reject ---")

    # PROCESS REMOVALS AND REDUCTIONS BY INDEX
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
                continue
            elif mod.action == "reduce":
                mod.new_ingredient_query = None
                original_weight = ing["weight_grams"]
                proposed_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                new_weight = min(proposed_weight, original_weight * 0.95)
                ing_copy = ing.copy()
                ing_copy["weight_grams"] = round(new_weight, 1)
                ing_copy["is_modified"] = True
                ing_copy["nutrition"] = calculate_nutrition(ing_copy.get("base_metadata", {}), ing_copy["weight_grams"])
                ing_copy["manually_reduced"] = True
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
            continue
        options_str = "\n".join([
            f"[{idx}] {res['metadata'].get('NaturalName', res['name'])}" for idx, res in enumerate(valid_results)
        ])
        pending.append({"mod": mod, "valid_results": valid_results, "options_str": options_str})

    if pending:
        batched_queries_str = "\n\n".join([
            f"QUERY {i}: \"{p['mod'].new_ingredient_query}\"\nOptions:\n{p['options_str']}" for i, p in enumerate(pending)
        ])
        batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
            BatchIngredientSelection, method="json_schema", strict=True
        )
        batch_result = batch_chain.invoke({
            "recipe_name": recipe_name, "requested_diet": requested_diet, "batched_queries_str": batched_queries_str,
        })
        selections = batch_result.selections
        while len(selections) < len(pending):
            selections.append(BatchSelectionItem(query_index=len(selections), best_index=-1, estimated_grams=0.0))

        sel_by_query_index = {s.query_index: s for s in batch_result.selections}

        for i, p in enumerate(pending):
            mod = p["mod"]
            valid_results = p["valid_results"]
            sel_item = sel_by_query_index.get(i)
            if sel_item is None:
                failed_searches.append(mod.new_ingredient_query)
                continue
            sel_idx = sel_item.best_index
            if sel_idx == -1 or not (0 <= sel_idx < len(valid_results)):
                failed_searches.append(mod.new_ingredient_query)
                continue

            new_item = valid_results[sel_idx]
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
                    substitution_map[str(mod.old_ingredient_index)]["new"] = new_name
                else:
                    applied_mods.append(f"- Substituted with {new_item['name']} ({mod.estimated_grams}g){alt_str}")
            elif mod.action == "add":
                new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                applied_mods.append(f"- Added: {new_name} ({mod.estimated_grams}g){alt_str}")

            new_nutrition = calculate_nutrition(new_item["metadata"], float(mod.estimated_grams))
            updated_ingredients.append({
                "name": new_item["name"],
                "natural_name": new_item["metadata"].get("NaturalName", new_item["name"]),
                "is_modified": True,
                "is_new_ingredient": True,
                "weight_grams": mod.estimated_grams,
                "nutrition": new_nutrition,
                "base_metadata": new_item["metadata"],
            })

    grand_totals = {}
    for ing in updated_ingredients:
        for key, value in ing.get("nutrition", {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value

    servings = state.get("current_recipe", {}).get("estimated_servings", 1)
    final_totals = {
        "total": {k: round(v, 2) for k, v in grand_totals.items()},
        "per_serving": {k: round(v / servings, 2) for k, v in grand_totals.items()},
    }

    return {
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": final_totals,
        "applied_modifications": applied_mods,
        "removed_raw_phrases": removed_raw_phrases,
        "failed_searches": failed_searches,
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
    formatted_nutri_lines = []
    if "per_serving" in nutri:
        for k, v in nutri["per_serving"].items():
            formatted_nutri_lines.append(f"- {k}: {v}")
    else:
        for k, v in nutri.items():
            formatted_nutri_lines.append(f"- {k}: {v}")
            
    full_nutrition_context = "\n".join(formatted_nutri_lines)

    # 1. Grab the original strings (for the measurements)
    raw_ingredients = current_recipe.get("ingredients", [])
    original_ingredient_list_str = "\n".join([f"- {ing}" for ing in raw_ingredients])

    search_type = state.get("search_type", "title")

    if state.get("mode") == "modify":
        validation_passed = state.get("validation_passed", True)
        if not validation_passed:
            feedback = state.get("validation_feedback", "The requested modifications couldn't be satisfied.")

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

        nutri_lines = []
        for key, val in updated_nutrition.items():
            nutri_lines.append(f"- {key}: {round(val, 2)}")
        full_nutrition_context = "\n".join(nutri_lines)

        updated_db_ingredients_list = []
        for ing in current_ingredients:
            if ing.get("is_new_ingredient"):
                name = ing.get('natural_name', ing.get('name'))
                meta = ing.get('base_metadata', {}) 
                formatted_string = format_culinary_amount(name, ing['weight_grams'], meta)
                updated_db_ingredients_list.append(f"- {formatted_string}")
            elif ing.get("manually_reduced"):
                original_display = ing.get('display_string', ing.get('natural_name', ing.get('name')))
                clean_display = strip_quantity(original_display)
                formatted_new_amount = format_culinary_amount(clean_display, ing['weight_grams'], ing.get('base_metadata', {}))
                updated_db_ingredients_list.append(f"- {formatted_new_amount} (Reduced)")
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

        rewritten_steps = "\n".join([
            f"{i + 1}. {step}" for i, step in enumerate(steps_response.steps)
        ])
        translated_ingredients = "\n".join(
            f"- {line.lstrip('- ').strip()}" for line in (steps_response.ingredients or [])
        ) or final_user_ingredients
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
    active_diet = state.get("diet") or state.get("user_profile", {}).get("diet")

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
    if active_diet and active_diet != "None":
        required_tag = DIET_TAG_MAP.get(active_diet)
        if required_tag:
            for ing in current_ingredients:
                tags = ing.get("base_metadata", {}).get("dietary_tags", [])
                if required_tag not in tags and "Water" not in ing.get("name"):
                    deterministic_errors.append(f"I couldn't successfully replace the '{ing.get('name')}' to make it {active_diet}.")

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