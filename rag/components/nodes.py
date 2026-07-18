from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import small_llm, qdrant_client, lang_model, translation_llm, intent_llm_base
from .state import (
    SystemState,
    TurnDecision,
    RecipeConstraints,
    RecipeSelection,
    SingleModification,
    RecipeModifications,
    BatchIngredientSelection,
)
from .tools import (
    search_ingredient_substitute,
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
    modification_prompt,
    modification_reasoning_prompt,
    long_summarization_prompt,
    short_summarization_prompt,
    batch_ingredient_selection_prompt,
    modification_steps_prompt,
    rejection_prompt,
)
from config import INGREDIENT_COLLECTION_NAME
import re
from difflib import SequenceMatcher

FASTTEXT_LANG_MAP = {
    "zh": "Chinese",
    "en": "English",
    "fr": "French",
    "pt": "Portuguese",
    "es": "Spanish",
    "ja": "Japanese",
    "tr": "Turkish",
    "ru": "Russian",
    "ar": "Arabic",
    "ko": "Korean",
    "th": "Thai",
    "it": "Italian",
    "de": "German",
    "vi": "Vietnamese",
    "ms": "Malay",
    "id": "Indonesian",
    "tl": "Filipino",
    "hi": "Hindi",
    "pl": "Polish",
    "cs": "Czech",
    "nl": "Dutch",
    "km": "Khmer",
    "my": "Burmese",
    "fa": "Persian",
    "gu": "Gujarati",
    "ur": "Urdu",
    "te": "Telugu",
    "mr": "Marathi",
    "he": "Hebrew",
    "bn": "Bengali",
    "ta": "Tamil",
    "uk": "Ukranian",
    "bo": "Tibetan",
    "kk": "Kazakh",
    "mn": "Mongolian",
    "ug": "Uyghur",
    "yue": "Cantonese"
}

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
}

GENERIC_INGREDIENT_WORDS = {
    "raw", "fresh", "dried", "cooked", "with", "salt", "salted", "sweet",
    "without", "added", "canned", "part", "skim", "reduced", "whole",
    "light", "regular", "table", "plain", "natural", "prepared",
}


def _candidates_display(candidates: list) -> str:
    if not candidates:
        return "(none)"
    lines = []
    for i, r in enumerate(candidates, start=1):
        name = r.get("Recipe Name") or r.get("title") or "Untitled"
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
        name = (r.get("Recipe Name") or r.get("title") or "").strip()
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
                name = r.get("Recipe Name") or "Untitled"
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
    has_bound = bool((state.get("current_recipe") or {}).get("Recipe Name")) or bool(
        state.get("current_recipe_ingredients")
    )

    chain = turn_decision_prompt | intent_llm_base.with_structured_output(TurnDecision, strict=True)
    result = chain.invoke({
        "phase": phase,
        "has_bound_recipe": str(has_bound),
        "candidates_str": _candidates_display(candidates),
        "user_profile_str": str(state.get("user_profile", {})),
        "chat_history": state["messages"][-6:],
    })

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
            "phase": "gather" if not result.ready_for_rag else "gather",
            "retrieved_recipes": [],
        })
        if result.ready_for_rag:
            updates["turn_action"] = "run_basic_rag"
            updates["mode"] = "suggest"
            updates["phase"] = "suggest_candidates"

    return updates


def companion_response_node(state: SystemState):
    """gather_more / discuss / need-selection replies without RAG."""
    print("--- NODE: COMPANION RESPONSE ---")
    action = state.get("turn_action")
    candidates = state.get("candidate_recipes") or []
    clarifying = state.get("clarifying_question") or ""
    bound_name = (state.get("current_recipe") or {}).get("Recipe Name")

    if action == "discuss":
        chat_history = state["messages"][-7:]
        if bound_name:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{bound_name}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        response = (discuss_prompt | small_llm).invoke({"chat_history": chat_history})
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
        })
        return {"messages": [response], "phase": "await_selection"}

    response = (gather_prompt | small_llm).invoke({
        "user_profile_str": str(state.get("user_profile", {})),
        "clarifying_question": clarifying or "What would you like to cook?",
        "chat_history": state["messages"][-5:],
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
            name = r.get("Recipe Name", "")
            raw_ings = r.get("ingredients", [])
            ing_str = ", ".join(raw_ings) if isinstance(raw_ings, list) else str(raw_ings)
            options_list.append(f"[{i}] {name}\n    Ingredients: {ing_str}")
        options_str = "\n\n".join(options_list)
        try:
            chain = recipe_selection_prompt | small_llm.with_structured_output(RecipeSelection, strict=True)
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
    if not candidates:
        msg = (
            "I searched my pantry but couldn't find recipes that fit those criteria. "
            "Want to try a different dish name or ingredient list?"
        )
        return {
            "messages": [AIMessage(content=msg)],
            "phase": "gather",
            "mode": "clarify",
        }

    lines = []
    for i, r in enumerate(candidates, start=1):
        name = r.get("Recipe Name") or r.get("title") or "Untitled"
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

    print(f"--- BOUND RECIPE: {selected.get('Recipe Name')} ---")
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


def classify_intent_node(state: SystemState):
    """Legacy wrapper — prefer classify_turn_node."""
    return classify_turn_node(state)


def extract_constraints_node(state: SystemState):
    print("--- NODE: EXTRACTING CONSTRAINTS ---")
    
    user_profile_str = str(state.get("user_profile", {}))
    
    chain = extraction_prompt | small_llm.with_structured_output(RecipeConstraints, strict=True)
    result = chain.invoke({
        "chat_history": state["messages"][-3:],
        "user_profile_str": user_profile_str
    })
    
    print(f"--- SEARCH QUERY: {result.search_query} ---")
    print(f"--- SEARCH TYPE: {result.search_type} ---")
    print(f"--- MACROS: Cal < {result.target_calories} | Pro > {result.target_protein}g ---")
    
    return {
        "search_query": result.search_query,
        "search_type": result.search_type,
        "beverage": result.beverage,
        "diet": result.diet,
        "target_calories": result.target_calories,
        "target_protein": result.target_protein,
        "target_carbs": result.target_carbs,
        "target_servings": result.target_servings
    }
    
def retrieve_recipes_node(state: dict):
    """Executes a semantic search in Qdrant applying the extracted filters with cross-encoder reranking."""
    
    print("--- RETRIEVING RECIPES ---")

    query = state.get("search_query", "")
    search_type = state.get("search_type", "title")
    beverage = state.get("beverage", None)
    diet = state.get('diet', None)
    
    results = suggest_recipe.invoke({
        "search_query": query,
        "search_type": search_type,
        "beverage": beverage,
        "diet": diet,
        "k": 5, 
    })
    
    # print(f"Search result: \n" + "\n".join([r.get("content", "") for r in results]))

    return {
        "retrieved_recipes": results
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
    if bound and bound.get("Recipe Name"):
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
    for ing_data in mapped_ingredients:
        ing_id = ing_data.get("mapped_id")
        grams = ing_data.get("grams_per_serving", 0)

        if ing_id in db_ingredients:
            payload = db_ingredients[ing_id]
            calc_nutri = calculate_nutrition(payload, float(grams))
            full_breakdown.append({
                "name": payload.get("Name"),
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
            "name": ing["name"],
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition,
            "base_metadata": ing["base_metadata"]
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
    
    if not target_cal and not target_pro and not target_carbs:
        return state 
        
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})
    current_cal = current_nutri.get("Calories (kcal)", 0)
    current_pro = current_nutri.get("Protein (g)", 0)
    current_carbs = current_nutri.get("Carbohydrates (g)", 0)
    
    if current_cal == 0: 
        return state
    
    candidates = []
    if target_cal and current_cal > 0:
        candidates.append(target_cal / current_cal)
    if target_pro and current_pro > 0:
        candidates.append(target_pro / current_pro)
    if target_carbs and current_carbs > 0:
        candidates.append(target_carbs / current_carbs)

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
            "name": ing["name"],
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition,
            "base_metadata": base_metadata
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

def modify_recipe_node(state: SystemState):
    def find_likely_target_indices(user_request: str, current_ingredients: list) -> list[int]:
        """Deterministic keyword pre-match: find ingredient indices whose name literally
        appears in the user's request. Used as a hint to the small model, not a replacement
        for its judgment — but it catches the 'named ingredient never touched' failure mode."""
        request_lower = user_request.lower()
        matches = []
        for idx, ing in enumerate(current_ingredients):
            name = (ing.get("natural_name") or ing.get("name", "")).lower()
            # check each significant word in the ingredient name against the request
            for word in re.findall(r"[a-z]{4,}", name):
                if word in request_lower:
                    matches.append(idx)
                    break
        return matches

    def shorten_for_prompt(name: str, max_words: int = 4) -> str:
        """
        Truncates a verbose USDA-style ingredient name down to its core clause for PROMPT DISPLAY ONLY.
        """
        core = name.split(",")[0].strip()
        words = core.split()
        if len(words) > max_words:
            core = " ".join(words[:max_words])
        return core

    print("--- NODE: MODIFYING RECIPE ---")
    failed_searches = []

    current_ingredients = state.get("current_recipe_ingredients", [])
    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

    recipe_name = state.get("current_recipe", {}).get("Recipe Name", "")
    requested_diet = state.get("diet") or state.get("user_profile", {}).get("diet", "None")
    latest_user_request = state["messages"][-1].content if state.get("messages") else ""
    
    ingredient_list_str = "\n".join([
        f"[{idx}] {shorten_for_prompt(i.get('natural_name') or i.get('name', 'Unknown'))} ({i['weight_grams']}g)"
        for idx, i in enumerate(current_ingredients)
    ])
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})

    # --- DETERMINISTIC PRE-MATCH: catch the "user named it, model missed it" failure mode ---
    likely_target_indices = find_likely_target_indices(latest_user_request, current_ingredients)
    if likely_target_indices:
        likely_targets_str = "\n".join([
            f"[{idx}] {shorten_for_prompt(current_ingredients[idx].get('natural_name', current_ingredients[idx].get('name')))}"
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
                if required_tag not in tags and "Water" not in ing.get("name", ""):
                    known_violators.append(f"[{idx}] {ing.get('natural_name', ing.get('name'))}")
                    violator_indices.add(idx)
                    
    violators_str = "\n".join(known_violators) if known_violators else "None automatically detected."

    active_diet_rules = DIET_RULES_MAP.get(
        requested_diet, 
        "- No strict standard dietary restrictions specified. Base adjustments purely on the user request."
    )

    try:
        reasoning_chain = modification_reasoning_prompt | intent_llm_base
        reasoning_result = reasoning_chain.invoke({
            "recipe_name": recipe_name,
            "ingredient_list_str": ingredient_list_str,
            "user_request": latest_user_request,
            "requested_diet": requested_diet,
            "diet_rules": active_diet_rules,
            "system_violators": violators_str,
            "likely_targets_str": likely_targets_str,
        })
        modification_plan = reasoning_result.content
    except Exception as e:
        print(f"--- MODIFY NODE ERROR: reasoning call failed ({e}) — degrading to safe rejection ---")
        return {
            "current_recipe_ingredients": current_ingredients,
            "total_nutrition": state.get("total_nutrition", {}),
            "applied_modifications": [],
            "failed_searches": [],
            "suspected_violators": violators_str,
            "modification_plan": "",
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- The modification engine encountered an internal error and could not process this request. Try a simpler or more specific request.",
        }
    print(f"--- MODIFICATION PLAN ---\n{modification_plan}")

    chain = modification_prompt | small_llm.with_structured_output(
        RecipeModifications, method="json_schema", strict=True
    )
    try:
        mod_result = chain.invoke({
            "recipe_name": recipe_name,
            "ingredient_list_str": ingredient_list_str,
            "modification_plan": modification_plan,
            "target_calories": state.get("target_calories", "N/A"),
            "target_protein": state.get("target_protein", "N/A"),
            "target_carbs": state.get("target_carbs", "N/A"),
            "current_calories": current_nutri.get("Calories (kcal)", 0),
            "current_protein": current_nutri.get("Protein (g)", 0),
            "current_carbs": current_nutri.get("Carbohydrates (g)", 0),
        })
    except Exception as e:
        print(f"--- MODIFY NODE ERROR: extraction call failed ({e}) — degrading to safe rejection ---")
        return {
            "current_recipe_ingredients": current_ingredients,
            "total_nutrition": state.get("total_nutrition", {}),
            "applied_modifications": [],
            "failed_searches": [],
            "suspected_violators": violators_str,
            "modification_plan": modification_plan,
            "validation_passed": False,
            "validation_feedback": "SYSTEM FAILURES:\n- The modification engine encountered an internal error while structuring the change. Try a simpler or more specific request.",
        }
    
    # --- ACTION-CONSISTENCY GUARD: catch "remove" chosen for a "less X" request ---
    REMOVAL_SIGNAL_WORDS = {"remove", "take out", "leave out", "without", "no more", "get rid of", "omit", "allergic", "allergy"}
    REDUCTION_SIGNAL_WORDS = {"less", "reduce", "lighter", "lower", "tone down", "cut back", "a bit less", "not as much"}

    request_lower = latest_user_request.lower()
    user_wants_reduction = any(w in request_lower for w in REDUCTION_SIGNAL_WORDS)
    user_wants_removal = any(w in request_lower for w in REMOVAL_SIGNAL_WORDS)

    if user_wants_reduction and not user_wants_removal:
        for mod in mod_result.modifications:
            if mod.action == "remove":
                print(f"--- ACTION GUARD: overriding 'remove' → 'reduce' for index {mod.old_ingredient_index} (user said 'less/reduce', not 'remove') ---")
                mod.action = "reduce"
                if not mod.estimated_grams or mod.estimated_grams <= 0:
                    # fall back to the existing 50% default in the reduce branch below
                    mod.estimated_grams = 0

    updated_ingredients = []
    applied_mods = []

    # Map all modifications by their target index for easy lookup
    mods_by_index = {}
    for mod in mod_result.modifications:
        if hasattr(mod, "old_ingredient_index") and mod.old_ingredient_index is not None:
            mods_by_index[mod.old_ingredient_index] = mod

    # --- SAFETY NET: substitute (never remove) any known diet violator the model missed ---
    for v_idx in violator_indices:
        existing = mods_by_index.get(v_idx)
        if existing is not None and existing.action in ("remove", "substitute"):
            continue

        ing = current_ingredients[v_idx]
        ing_name = ing.get("natural_name", ing.get("name", ""))
        print(f"--- SAFETY NET: model missed violator '{ing_name}' at index {v_idx}, searching for substitute ---")

        sub_results = search_ingredient_substitute.invoke({
            "query": f"{requested_diet}-compliant alternative to {ing_name}",
            "diet": requested_diet,
            "k": 3,
        })
        sub_results = [r for r in sub_results if r.get("relevance_score", 0) >= 0.01]

        if sub_results:
            mods_by_index[v_idx] = SingleModification(
                action="substitute",
                old_ingredient_index=v_idx,
                new_ingredient_query=f"{requested_diet}-compliant alternative to {ing_name}",
                estimated_grams=ing.get("weight_grams", 0),
            )
        else:
            print(f"--- SAFETY NET: no substitute found for '{ing_name}', leaving as-is — validate_recipe_node will reject ---")

    # 6. PROCESS REMOVALS AND REDUCTIONS BY INDEX
    for idx, ing in enumerate(current_ingredients):
        mod = mods_by_index.get(idx)
        
        if mod:
            if mod.action == "remove":
                print(f"--- REMOVE: Dropping index {idx} ('{ing.get('name')}') ---")
                applied_mods.append(f"- Removed: {ing.get('natural_name', ing.get('name'))}")
                continue
                
            elif mod.action == "substitute":
                print(f"--- SUBSTITUTE: Dropping index {idx} ('{ing.get('name')}') ---")
                continue
                
            elif mod.action == "reduce":
                original_weight = ing["weight_grams"]
                proposed_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                new_weight = min(proposed_weight, original_weight * 0.95)  # enforce an actual reduction, minimum 5%

                ing_copy = ing.copy()
                ing_copy["weight_grams"] = round(new_weight, 1)
                ing_copy["nutrition"] = calculate_nutrition(ing_copy.get("base_metadata", {}), ing_copy["weight_grams"])
                ing_copy["manually_reduced"] = True

                applied_mods.append(f"- Reduced: {ing_copy.get('natural_name', ing_copy.get('name'))} from {original_weight}g to {ing_copy['weight_grams']}g")
                updated_ingredients.append(ing_copy)
        else:
            updated_ingredients.append(ing.copy())

    # 3. Handle Additions/Substitutions — search first, then ONE batched LLM selection call
    plain_adds = [
        mod for mod in mod_result.modifications
        if mod.action == "add" and mod.new_ingredient_query
    ]
    indexed_substitutes = [
        mod for mod in mods_by_index.values()
        if mod.action == "substitute" and mod.new_ingredient_query
    ]
    candidate_mods = plain_adds + indexed_substitutes

    pending = []  # list of dicts: {mod, valid_results, options_str}
    if candidate_mods:
        batch_queries = [mod.new_ingredient_query for mod in candidate_mods]
        batch_search_results = search_ingredient_hybrid_batch.invoke({
            "queries": batch_queries,
            "diet": requested_diet,
            "k": 7,
        })

        for mod, search_results in zip(candidate_mods, batch_search_results):
            valid_results = [r for r in search_results if r.get("relevance_score", 0) >= 0.01]
            if not valid_results:
                print(f"--- SELECTOR ESCAPE: '{mod.new_ingredient_query}' — no valid culinary match found. ---")
                failed_searches.append(mod.new_ingredient_query)
                continue
            options_str = "\n".join([
                f"[{idx}] {res['metadata'].get('Natural Name', res['name'])}"
                for idx, res in enumerate(valid_results)
            ])
            pending.append({"mod": mod, "valid_results": valid_results, "options_str": options_str})

    if pending:
        batched_queries_str = "\n\n".join([
            f"QUERY {i}: \"{p['mod'].new_ingredient_query}\"\nOptions:\n{p['options_str']}"
            for i, p in enumerate(pending)
        ])
        batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
            BatchIngredientSelection, strict=True
        )
        batch_result = batch_chain.invoke({
            "recipe_name": recipe_name,
            "requested_diet": requested_diet,
            "batched_queries_str": batched_queries_str,
        })
        selections = batch_result.selections

        while len(selections) < len(pending):
            selections.append(-1)

        for p, sel_idx in zip(pending, selections):
            mod = p["mod"]
            valid_results = p["valid_results"]
            if sel_idx == -1 or not (0 <= sel_idx < len(valid_results)):
                print(f"--- SELECTOR ESCAPE: '{mod.new_ingredient_query}' — batched selector rejected all options. ---")
                failed_searches.append(mod.new_ingredient_query)
                continue

            new_item = valid_results[sel_idx]

            if mod.action == "substitute":
                if mod.old_ingredient_index is not None and 0 <= mod.old_ingredient_index < len(current_ingredients):
                    old_ing = current_ingredients[mod.old_ingredient_index]
                    old_name = old_ing.get("natural_name", old_ing.get("name", ""))
                    applied_mods.append(f"- Substituted: {old_name} with {new_item['name']} ({mod.estimated_grams}g)")
                else:
                    applied_mods.append(f"- Substituted with {new_item['name']} ({mod.estimated_grams}g)")
            elif mod.action == "add":
                applied_mods.append(f"- Added: {new_item['name']} ({mod.estimated_grams}g)")

            new_nutrition = calculate_nutrition(new_item["metadata"], float(mod.estimated_grams))
            updated_ingredients.append({
                "name": new_item["name"],
                "natural_name": new_item["metadata"].get("Natural Name", new_item["name"]),
                "weight_grams": mod.estimated_grams,
                "nutrition": new_nutrition,
                "base_metadata": new_item["metadata"]
            })
            print(f"--- ADD/SUB: Added '{new_item['name']}' ({mod.estimated_grams}g) ---")

    # 4. Recalculate Totals
    grand_totals = {}
    for ing in updated_ingredients:
        for key, value in ing.get("nutrition", {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value
                
    servings = state.get("current_recipe", {}).get("estimated_servings", 1)
    final_totals = {
        "total": {k: round(v, 2) for k, v in grand_totals.items()},
        "per_serving": {k: round(v / servings, 2) for k, v in grand_totals.items()}
    }

    return {
        "current_recipe_ingredients": updated_ingredients,
        "total_nutrition": final_totals,
        "applied_modifications": applied_mods,
        "failed_searches": failed_searches,
        "suspected_violators": violators_str,
        "modification_plan": modification_plan
    }

def generate_response_node(state: SystemState):
    """Generate LLM's respond based on current mode"""

    mode = state.get("mode")
    phase_after = "await_selection"
    if mode == "modify":
        phase_after = "modify"

    if mode == "clarify":
        question = state.get("clarifying_question", "I'd love to help! To get us started, are we looking for something to eat, something to drink, or planning for a get-together?")
        return {"messages": [AIMessage(content=question)], "phase": state.get("phase") or "gather"}

    if mode == "discuss":
        chat_history = state["messages"][-7:]
        current_recipe = state.get("current_recipe")
        if current_recipe:
            recipe_context = SystemMessage(
                content=f"[Context: The user currently has '{current_recipe.get('Recipe Name')}' loaded.]"
            )
            chat_history = [recipe_context] + chat_history
        discuss_chain = discuss_prompt | small_llm
        response = discuss_chain.invoke({"chat_history": chat_history})
        return {"messages": [response], "phase": state.get("phase") or "gather"}

    current_recipe = state.get("current_recipe")
    if not current_recipe:
        error_msg = "I searched my pantry, but I couldn't find a recipe that fits those specific criteria! Could we try a different cuisine or maybe a different main ingredient?"
        return {"messages": [AIMessage(content=error_msg)], "phase": "gather"}

    recipe_name = current_recipe.get("Recipe Name", "")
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
                rejection_prompt.invoke({"feedback": feedback}).to_messages() + state["messages"][-3:]
            )
            return {"messages": [response], "phase": phase_after}

    # --- NORMAL SUCCESS PATH ---
        current_ingredients = state.get("current_recipe_ingredients", [])

        applied_mods = state.get("applied_modifications", [])
        applied_mods_str = "\n".join(applied_mods) if applied_mods else "No structural ingredient changes applied."

        updated_db_ingredients = "\n".join([
            f"- {ing.get('natural_name', ing['name'])} ({ing['weight_grams']}g)"
            for ing in current_ingredients
        ])

        removed_names = []
        for line in applied_mods:
            if line.startswith("- Removed:") or line.startswith("- Substituted:"):
                removed_names.append(line.split(":", 1)[1].split(" with ")[0].strip())

        steps_chain = modification_steps_prompt | small_llm
        steps_response = steps_chain.invoke({
            "recipe_name": recipe_name,
            "updated_db_ingredients": updated_db_ingredients,
            "removed_names_str": ", ".join(removed_names) if removed_names else "None",
            "instruction_str": instruction_str,
        })
        rewritten_steps = steps_response.content.strip()

        target_lines = []
        if state.get("target_calories"):
            target_lines.append(f"Target calories: ≤{state.get('target_calories')} kcal")
        if state.get("target_protein"):
            target_lines.append(f"Target protein: ≥{state.get('target_protein')}g")
        if state.get("target_carbs"):
            target_lines.append(f"Target carbs: ≤{state.get('target_carbs')}g")
        targets_note = ("\n" + "\n".join(target_lines)) if target_lines else ""

        final_text = (
            f"**{recipe_name} (Modified)**\n\n"
            f"**What changed:**\n"
            f"{applied_mods_str}\n\n"
            f"**Nutrition (Per Serving):**\n"
            f"{full_nutrition_context}{targets_note}\n\n"
            f"**Ingredients (Servings: {current_recipe.get('estimated_servings', 1)}):**\n"
            f"{updated_db_ingredients}\n\n"
            f"**Cooking Steps:**\n"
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
            "chat_history": state["messages"][-5:] 
        })
    return {"messages": [response], "phase": phase_after}
def summarize_memory_node(state: SystemState):
    print("--- NODE: SUMMARIZING MEMORY & EXTRACTING PROFILE ---")
    messages = state["messages"]

    # Only count actual conversation turns
    conversational = [m for m in messages if isinstance(m, (HumanMessage, AIMessage))]
    print(f"--- SUMMARIZER: total={len(messages)}, conversational={len(conversational)} ---")

    current_profile = state.get("user_profile", {})
    current_preferences = current_profile.get("preferences", "None")

    # --- 1. Long-term profile update (permanent preferences only) ---
    history_text_recent = "\n".join([f"{m.type}: {m.content}" for m in messages[-4:]])
    profile_chain = long_summarization_prompt | small_llm
    profile_update = profile_chain.invoke({
        "history_text": history_text_recent,
        "current_profile_str": current_preferences
    })
    current_profile["preferences"] = profile_update.content

    # --- 2. Short-term compression ---
    if len(conversational) <= 6:
        return {"user_profile": current_profile}

    # Compress only conversational messages, keep the last exchange intact
    conv_to_compress = conversational[:-2]
    if not conv_to_compress:
        return {"user_profile": current_profile}

    history_text_full = "\n".join([f"{m.type}: {m.content}" for m in conv_to_compress])

    compression_chain = short_summarization_prompt | small_llm
    compressed = compression_chain.invoke({"history_text": history_text_full})

    summary_message = SystemMessage(
        content=f"Summary of previous conversation:\n{compressed.content}"
    )

    delete_commands = [RemoveMessage(id=m.id) for m in conv_to_compress]

    return {
        "user_profile": current_profile,
        "messages": delete_commands + [summary_message]
    }

def translate_to_english_node(state: SystemState):
    print("--- NODE: PRE-TRANSLATION (USER TO ENGLISH) ---")
    
    last_user_message = state["messages"][-1]
    clean_text = last_user_message.content.replace("\n", " ")
    
    try:
        predictions = lang_model.predict(clean_text)
        detected_lang_code = predictions[0][0].replace("__label__", "")
        

        full_lang_name = FASTTEXT_LANG_MAP.get(detected_lang_code, detected_lang_code)
        
        print(f"--- DETECTED LANGUAGE: {full_lang_name} ({detected_lang_code}) ---")
        
        if detected_lang_code == 'en':
            return {"user_language": "English"}
            
        prompt = f"Translate the following segment into English, without additional explanation.\n\n{last_user_message.content}"
        english_translation = translation_llm.invoke(prompt).content.strip()
        
        new_english_msg = HumanMessage(content=english_translation)
        
        delete_foreign_msg = RemoveMessage(id=last_user_message.id)
        
        return {
            "user_language": full_lang_name, 
            "messages": [delete_foreign_msg, new_english_msg]
        }

    except Exception as e:
        print(f"ERROR IN PRE-TRANSLATION: {e}")
        return {"user_language": "English"}


def translate_to_user_lang_node(state: SystemState):
    print("--- NODE: POST-TRANSLATION (ENGLISH TO USER) ---")
    
    user_language = state.get("user_language", "English")
    
    if user_language.lower() == "english":
        print("--- NO TRANSLATION NEEDED ---")
        return {"messages": []}
        
    english_response = state["messages"][-1]
    
    prompt = f"Translate the following segment into {user_language}, without additional explanation.\n\n{english_response.content}"
    
    try:
        translated_result = translation_llm.invoke(prompt)
        
        delete_english_msg = RemoveMessage(id=english_response.id)
        final_translated_msg = AIMessage(content=translated_result.content)
        
        print(f"--- TRANSLATED RESPONSE TO {user_language.upper()} SUCCESSFULLY ---")
        return {"messages": [delete_english_msg, final_translated_msg]}
        
    except Exception as e:
        print(f"ERROR IN POST-TRANSLATION: {e}")
        return {"messages": []}

def validate_recipe_node(state: SystemState):
    print("--- NODE: VALIDATING RECIPE (DETERMINISTIC ONLY) ---")
    
    current_ingredients = state.get("current_recipe_ingredients", [])
    nutri = state.get("total_nutrition", {}).get("per_serving", {})
    
    target_cal = state.get("target_calories")
    target_pro = state.get("target_protein")
    target_carbs = state.get("target_carbs")
    active_diet = state.get("diet") or state.get("user_profile", {}).get("diet")

    deterministic_errors = []

    # 1. Catch Database Failures
    failed_searches = state.get("failed_searches", [])
    if failed_searches:
        missing_items = ", ".join(failed_searches)
        deterministic_errors.append(f"The database lacks ingredients for: [{missing_items}]. Try broader search terms.")

    # 2. Check Macro Tolerances (15%)
    tolerance = 0.15
    if target_cal:
        curr_cal = nutri.get("Calories (kcal)", 0)
        if not (target_cal * (1 - tolerance) <= curr_cal <= target_cal * (1 + tolerance)):
            deterministic_errors.append(f"Calories ({curr_cal}) missed target ({target_cal}).")
            
    if target_pro:
        curr_pro = nutri.get("Protein (g)", 0)
        if curr_pro < (target_pro * 0.9): 
            deterministic_errors.append(f"Protein ({curr_pro}g) is below target ({target_pro}g).")

    if target_carbs:
        curr_carbs = nutri.get("Carbohydrates (g)", 0)
        if curr_carbs > target_carbs * (1 + tolerance):
            deterministic_errors.append(f"Carbohydrates ({curr_carbs}g) exceeded target ({target_carbs}g).")

    # 3. Check Dietary Tags
    if active_diet and active_diet != "None":
        required_tag = DIET_TAG_MAP.get(active_diet)
        if required_tag:
            for ing in current_ingredients:
                tags = ing.get("base_metadata", {}).get("dietary_tags", [])
                if required_tag not in tags and "Water" not in ing.get("name", ""):
                    deterministic_errors.append(f"'{ing.get('name')}' violates the {active_diet} diet.")

    # --- Routing Logic ---
    if deterministic_errors:
        combined_feedback = "SYSTEM FAILURES:\n- " + "\n- ".join(deterministic_errors)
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