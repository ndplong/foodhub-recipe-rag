from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import (
    small_llm,
    qdrant_client,
    lang_model,
    translation_llm,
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
    ModificationStrategy,
    ModificationStrategyOptions,
    ModificationCoherenceCheck,
    BatchSelectionItem,
    BatchIngredientSelection,
    RecipeSteps,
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
    modification_strategies_prompt,
    modification_coherence_prompt,
    modification_options_reply_prompt,
    long_summarization_prompt,
    short_summarization_prompt,
    batch_ingredient_selection_prompt,
    modification_steps_prompt,
    rejection_prompt,
)
from config import INGREDIENT_COLLECTION_NAME
from .language import (
    is_vietnamese,
    normalize_language_code,
    reply_language_from_state,
    reply_language_name,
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

def strip_quantity(display_str: str) -> str:
    """Strips leading numbers, fractions, and common culinary units from the original string."""
    pattern = r'^[\d\s\/\.\-]+(?:cups?|tbsp|tsp|oz|ounces?|grams?|g|slices?|lbs?|pounds?|pieces?|medium|large|small)?\s+'
    return re.sub(pattern, '', display_str, flags=re.IGNORECASE).capitalize()

def _shorten_for_prompt(name: str) -> str:
        parts = name.split(",")
        if len(parts) > 2:
            return ", ".join(part.strip() for part in parts[:2])
        return name.strip()

def find_likely_target_indices(user_request: str, current_ingredients: list, threshold: float = 0.65) -> list[int]:
    """Semantic match using spaCy noun extraction + BGE-M3 embeddings."""
    if not user_request or not current_ingredients:
        return []

    # 1. Use spaCy to strip conversational filler and extract ONLY the nouns
    req_doc = nlp(user_request.lower())
    extracted_nouns = []
    
    for token in req_doc:
        # Keep only meaningful nouns, ignoring verbs, stop words, and signal words
        if token.pos_ in ("NOUN", "PROPN") and token.is_alpha:
            if token.lemma_ not in GENERIC_INGREDIENT_WORDS and token.lemma_ not in REMOVAL_SIGNAL_WORDS and token.lemma_ not in REDUCTION_SIGNAL_WORDS:
                extracted_nouns.append(token.text)
                
    # If we couldn't isolate a noun, fall back to the raw request
    clean_target = " ".join(extracted_nouns) if extracted_nouns else user_request.lower()

    # 2. Embed the CLEAN target ingredient
    req_encoded = embedding_model.encode([clean_target], return_dense=True, return_sparse=False, return_colbert_vecs=False)
    req_vec = req_encoded['dense_vecs'][0]
    req_norm = np.linalg.norm(req_vec)
    
    if req_norm == 0:
        return []

    matches = []
    
    # 3. Compare the clean target against each recipe ingredient
    for idx, ing in enumerate(current_ingredients):
        name = (ing.get("display_string") or ing.get("natural_name") or ing.get("name") or "").strip()
        if not name:
            continue
            
        ing_encoded = embedding_model.encode([name], return_dense=True, return_sparse=False, return_colbert_vecs=False)
        ing_vec = ing_encoded['dense_vecs'][0]
        ing_norm = np.linalg.norm(ing_vec)
        
        if ing_norm == 0:
            continue
            
        # Calculate Cosine Similarity
        similarity = np.dot(req_vec, ing_vec) / (req_norm * ing_norm)
        
        # 4. Keep if it passes the semantic threshold
        if similarity >= threshold:
            matches.append(idx)
            
    return matches

def format_culinary_amount(name: str, grams: float, metadata: dict) -> str:
    """Converts raw grams back into human-readable culinary units."""
    conversions = metadata.get("unit_conversions", {})
    
    # Fallback to grams if we don't have conversion data
    if not conversions:
        return f"{name} ({round(grams, 1)}g)"
        
    category = conversions.get("category", "")
    
    # 1. Produce/Items measured in whole pieces
    if category in ["produce_small", "piece", "produce_medium", "produce_large"] and "piece" in conversions:
        count = round(grams / conversions["piece"])
        if count > 0:
            return f"{count} {name}"
            
    # 2. Liquids and Powders measured in cups
    if "cup" in conversions:
        cups = grams / conversions["cup"]
        if cups >= 0.125: # At least 2 tablespoons (1/8 cup)
            frac = fractions.Fraction(cups).limit_denominator(8)
            whole = frac.numerator // frac.denominator
            rem = frac.numerator % frac.denominator
            
            if whole > 0 and rem > 0:
                amount_str = f"{whole} {rem}/{frac.denominator}"
            elif rem > 0:
                amount_str = f"{rem}/{frac.denominator}"
            else:
                amount_str = f"{whole}"
                
            # Pluralize cup if needed
            cup_word = "cups" if whole > 1 or (whole == 1 and rem > 0) else "cup"
            return f"{amount_str} {cup_word} {name}"
            
    # 3. Spices measured in teaspoons (less than 3 tsp)
    if category in ["spice", "herb", "powder"] and "cup" in conversions:
        tsp_weight = conversions["cup"] / 48 # 48 tsp in a cup
        tsps = round((grams / tsp_weight) * 4) / 4 # Round to nearest quarter tsp
        if 0 < tsps < 3: 
            frac = fractions.Fraction(tsps).limit_denominator(4)
            whole = frac.numerator // frac.denominator
            rem = frac.numerator % frac.denominator
            amount_str = f"{whole} {rem}/{frac.denominator}" if whole > 0 and rem > 0 else (f"{rem}/{frac.denominator}" if rem > 0 else f"{whole}")
            return f"{amount_str} tsp {name}"

    # Fallback
    return f"{name} ({round(grams, 1)}g)"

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

    # Backstop: a phase=gather turn with a named dish / clear recipe request should never
    # fall through to gather_more, regardless of what the LLM decided.
    if phase == "gather" and not has_bound and not candidates and action != "run_basic_rag":
        latest_text = (state["messages"][-1].content or "").lower() if state.get("messages") else ""
        recipe_request_patterns = (
            "recipe for", "recipe of", "how to make", "find me", "give me",
            "i want to make", "i want to cook", "looking for a recipe",
        )
        if any(p in latest_text for p in recipe_request_patterns):
            print(f"--- BACKSTOP: LLM said '{action}' (ready={result.ready_for_rag}) but message is a clear recipe request → forcing run_basic_rag ---")
            action = "run_basic_rag"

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

    # Deterministic backstop: bound recipe + clear change request must be "modify",
    # regardless of what phase/action the LLM guessed.
    if has_bound and action not in ("modify", "select_modification"):
        change_signal_words = (
            "vegan", "vegetarian", "pescetarian", "gluten free", "gluten-free",
            "dairy free", "dairy-free", "nut free", "nut-free", "alcohol",
            "swap", "substitute", "replace", "instead of", "add ", "remove",
            "less ", "more ", "reduce", "without", "allergic", "calorie",
            "protein", "carb",
        )
        latest_text = (state["messages"][-1].content or "").lower() if state.get("messages") else ""
        if any(w in latest_text for w in change_signal_words):
            print(f"--- BACKSTOP: LLM said '{action}' but bound recipe + change keywords detected → forcing modify ---")
            action = "modify"
            mode = "modify"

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

    # Deterministic short-circuit: if we're waiting on a modification-option pick, don't let
    # the general LLM router re-interpret it — resolve it directly.
    if (state.get("phase") == "await_modification_selection") and (state.get("pending_modification_options")):
        action = "select_modification"
        mode = "modify"
        updates["turn_action"] = action
        updates["mode"] = mode
        updates["selected_name_or_index"] = state["messages"][-1].content if state.get("messages") else None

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

    # Deterministic backstop: Only trust an extracted diet if the user's own recent ext actually names that diet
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
    for strat, check in zip(strategies_result.options, coherence_results):
        if check.is_coherent:
            validated_options.append({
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
    violator_indices = set(ctx["violator_indices"]) # convert back to set for fast lookup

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

    # --- SAFETY NET: substitute (never remove) any known diet violator the chosen strategy missed ---
    missed_violators = []
    for v_idx in violator_indices:
        existing = mods_by_index.get(v_idx)
        if existing is None or existing.action not in ("remove", "substitute"):
            missed_violators.append(v_idx)

    if missed_violators:
        print(f"--- SAFETY NET: strategy missed {len(missed_violators)} violators, executing batched search ---")
        batch_queries = []
        exclude_ids = []
        for v_idx in missed_violators:
            ing = current_ingredients[v_idx]
            ing_name = ing.get("display_string") or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
            batch_queries.append(f"alternative to {ing_name}")
            exclude_ids.append(ing.get("base_metadata", {}).get("ID"))
            
        # Call Qdrant ONCE for all missed violators
        batch_sub_results = search_ingredient_hybrid_batch.invoke({
            "queries": batch_queries, "diet": requested_diet, "k": 3, "exclude_ids": exclude_ids
        })
        
        for v_idx, sub_results, query in zip(missed_violators, batch_sub_results, batch_queries):
            ing = current_ingredients[v_idx]
            ing_name = ing.get("display_string") or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
            
            if sub_results:
                mods_by_index[v_idx] = SingleModification(
                    action="substitute",
                    old_ingredient_index=v_idx,
                    ingredient_name=ing_name,
                    new_ingredient_query=query,
                    estimated_grams=ing.get("weight_grams", 0),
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

    # ADDITIONS/SUBSTITUTIONS — search, then ONE batched LLM selection call
    plain_adds = [mod for mod in mod_result.modifications if mod.action == "add" and mod.new_ingredient_query]
    indexed_substitutes = [mod for mod in mods_by_index.values() if mod.action == "substitute" and mod.new_ingredient_query]
    candidate_mods = plain_adds + indexed_substitutes

    pending = []
    if candidate_mods:
        batch_queries = [mod.new_ingredient_query for mod in candidate_mods]
        exclude_ids = []
        for mod in candidate_mods:
            if mod.action == "substitute" and mod.old_ingredient_index is not None:
                old_ing = current_ingredients[mod.old_ingredient_index]
                exclude_ids.append(old_ing.get("base_metadata", {}).get("ID"))
            else:
                exclude_ids.append(None)  # 'add' has no source ingredient to exclude
        print(f"--- DEBUG: requested_diet={requested_diet!r} queries={batch_queries} ---")
        batch_search_results = search_ingredient_hybrid_batch.invoke({
            "queries": batch_queries, "diet": requested_diet, "k": 7, "exclude_ids": exclude_ids,
        })
        for mod, valid_results in zip(candidate_mods, batch_search_results):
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

def modify_recipe_node(state: SystemState):
    print("--- NODE: MODIFYING RECIPE ---")
    failed_searches = []

    current_ingredients = state.get("current_recipe_ingredients", [])
    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

    recipe_name = state.get("current_recipe", {}).get("RecipeName", "")
    requested_diet = state.get("diet")
    latest_user_request = state["messages"][-1].content if state.get("messages") else ""

    if not requested_diet or requested_diet == "None":
        for diet_key in DIET_TAG_MAP.keys():
            if diet_key.lower() in latest_user_request.replace("-", " "):
                requested_diet = diet_key
                break

    if not requested_diet or requested_diet == "None":
        requested_diet = state.get("user_profile", {}).get("diet", "None")
    
    ingredient_list_str = "\n".join([
        f"[{idx}] {i.get('display_string') or _shorten_for_prompt(i.get('name') or i.get('natural_name') or 'Unknown')} ({i['weight_grams']}g)"
        for idx, i in enumerate(current_ingredients)
    ])
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})

    # --- DETERMINISTIC PRE-MATCH: catch the "user named it, model missed it" failure mode ---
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


    try:
        reasoning_chain = modification_reasoning_prompt | intent_llm_base
        reasoning_result = reasoning_chain.invoke({
            "recipe_name": recipe_name,
            "ingredient_list_str": ingredient_list_str,
            "user_request": latest_user_request,
            "detected_intent": detected_intent,
            "requested_diet": requested_diet,
            "diet_rules": active_diet_rules,
            "system_violators": violators_str,
            "likely_targets_str": likely_targets_str,
            "target_calories": state.get("target_calories", "N/A"),
            "target_protein": state.get("target_protein", "N/A"),
            "target_carbs": state.get("target_carbs", "N/A"),
            "current_calories": current_nutri.get("Calories (kcal)", 0),
            "current_protein": current_nutri.get("Protein (g)", 0),
            "current_carbs": current_nutri.get("Carbohydrates (g)", 0),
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

        indices_substituted = {
            mod.old_ingredient_index
            for mod in mod_result.modifications
            if mod.action == "substitute"
            and mod.old_ingredient_index is not None
        }

        mod_result.modifications = [
            mod for mod in mod_result.modifications
            if not (
                mod.action == "remove"
                and mod.old_ingredient_index in indices_substituted
            )
        ]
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
    
    n_ingredients = len(current_ingredients)
    valid_modifications = []
    for mod in mod_result.modifications:
        if mod.old_ingredient_index is not None and not (0 <= mod.old_ingredient_index < n_ingredients):
            print(f"--- INDEX GUARD: dropping hallucinated index {mod.old_ingredient_index} ---")
            continue  # always drop — don't guess at reinterpreting intent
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

    # Map all modifications by their target index for easy lookup
    mods_by_index = {}
    for mod in mod_result.modifications:
        if mod.old_ingredient_index is None:
            continue
        mods_by_index[mod.old_ingredient_index] = mod

    # --- SAFETY NET: substitute (never remove) any known diet violator the model missed ---
    for v_idx in violator_indices:
        existing = mods_by_index.get(v_idx)
        if existing is not None and existing.action in ("remove", "substitute"):
            continue

        ing = current_ingredients[v_idx]
        ing_name = ing.get("display_string") or _shorten_for_prompt(ing.get("name") or ing.get("natural_name") or "")
        print(f"--- SAFETY NET: model missed violator '{ing_name}' at index {v_idx}, searching for substitute ---")

        sub_results = search_ingredient_substitute.invoke({
            "query": ing_name,
            "diet": requested_diet,
            "k": 3,
        })
        if sub_results:
            mods_by_index[v_idx] = SingleModification(
                action="substitute",
                old_ingredient_index=v_idx,
                ingredient_name=ing_name,
                new_ingredient_query=f"alternative to {ing_name}",
                estimated_grams=ing.get("weight_grams", 0),
            )
            substitution_map[str(v_idx)] = {
                "old": ing_name,
                "new": f"alternative to {ing_name}",
            }
        else:
            print(f"--- SAFETY NET: no substitute found for '{ing_name}', leaving as-is — validate_recipe_node will reject ---")

    # 6. PROCESS REMOVALS AND REDUCTIONS BY INDEX
    for idx, ing in enumerate(current_ingredients):
        mod = mods_by_index.get(idx)
        
        if mod:
            if mod.action == "remove":
                display_name = ing.get("display_string") or ing.get("natural_name") or ing.get("name")
                print(f"--- REMOVE: Dropping index {idx} ('{display_name}') ---")
                applied_mods.append(f"- Removed: {display_name}")
                removed_raw_phrases.append(ing.get("display_string") or ing.get("name"))
                continue
                
            elif mod.action == "substitute":
                display_name = ing.get("display_string") or ing.get("natural_name") or ing.get("name")
                print(f"--- SUBSTITUTE: Dropping index {idx} ('{display_name}') ---")
                removed_raw_phrases.append(ing.get("display_string") or ing.get("name"))
                continue
                
            elif mod.action == "reduce":
                mod.new_ingredient_query = None
                original_weight = ing["weight_grams"]
                proposed_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                new_weight = min(proposed_weight, original_weight * 0.95)  # enforce an actual reduction, minimum 5%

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

        for mod, valid_results in zip(candidate_mods, batch_search_results):
            if not valid_results:
                print(f"--- SELECTOR ESCAPE: '{mod.new_ingredient_query}' — no valid culinary match found. ---")
                failed_searches.append(mod.new_ingredient_query)
                continue
            options_str = "\n".join([
                f"[{idx}] {res['metadata'].get('NaturalName', res['name'])}"
                for idx, res in enumerate(valid_results)
            ])
            pending.append({"mod": mod, "valid_results": valid_results, "options_str": options_str})

    if pending:
        batched_queries_str = "\n\n".join([
            f"QUERY {i}: \"{p['mod'].new_ingredient_query}\"\nOptions:\n{p['options_str']}"
            for i, p in enumerate(pending)
        ])
        batch_chain = batch_ingredient_selection_prompt | small_llm.with_structured_output(
            BatchIngredientSelection,
            method="json_schema",
            strict=True,
        )
        batch_result = batch_chain.invoke({
            "recipe_name": recipe_name,
            "requested_diet": requested_diet,
            "batched_queries_str": batched_queries_str,
        })
        selections = batch_result.selections

        while len(selections) < len(pending):
            selections.append(BatchSelectionItem(query_index=len(selections), best_index=-1, estimated_grams=0.0))

        for p, sel_item in zip(pending, selections):
            mod = p["mod"]
            valid_results = p["valid_results"]
            sel_idx = sel_item.best_index
            if sel_idx == -1 or not (0 <= sel_idx < len(valid_results)):
                print(f"--- SELECTOR ESCAPE: '{mod.new_ingredient_query}' — batched selector rejected all options. ---")
                failed_searches.append(mod.new_ingredient_query)
                continue

            new_item = valid_results[sel_idx]

            # --- WEIGHT: use the selection-time estimate (knows the real matched ingredient), ---
            final_grams = sel_item.estimated_grams
            if final_grams is None or final_grams <= 0:
                print(f"--- WEIGHT GUARD: selector returned {final_grams}g for '{mod.new_ingredient_query}', forcing 5g floor ---")
                final_grams = 5.0
            mod.estimated_grams = final_grams

            if mod.action == "substitute":
                if mod.old_ingredient_index is not None and 0 <= mod.old_ingredient_index < len(current_ingredients):
                    old_ing = current_ingredients[mod.old_ingredient_index]
                    old_name = old_ing.get("display_string") or old_ing.get("natural_name") or old_ing.get("name")
                    new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                    applied_mods.append(f"- Substituted: {old_name} with {new_name} ({mod.estimated_grams}g)")
                    substitution_map[str(mod.old_ingredient_index)]["new"] = new_name
                else:
                    applied_mods.append(f"- Substituted with {new_item['name']} ({mod.estimated_grams}g)")
            elif mod.action == "add":
                new_name = new_item["metadata"].get("NaturalName", new_item["name"])
                applied_mods.append(f"- Added: {new_name} ({mod.estimated_grams}g)")

            new_nutrition = calculate_nutrition(new_item["metadata"], float(mod.estimated_grams))
            updated_ingredients.append({
                "name": new_item["name"],
                "natural_name": new_item["metadata"].get("NaturalName", new_item["name"]),
                "is_modified": True,
                "is_new_ingredient": True,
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
        "removed_raw_phrases": removed_raw_phrases,
        "failed_searches": failed_searches,
        "suspected_violators": violators_str,
        "modification_plan": modification_plan,
        "substitution_map": substitution_map,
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

        current_names_for_check = [
            ing.get("display_string") or ing.get("natural_name") or ing.get("name", "")
            for ing in current_ingredients
        ]
        stale_issues = _find_stale_references(steps_response.steps, raw_phrases_list, current_names_for_check)
        if stale_issues:
            print(f"--- STALE REFERENCE REPAIR NEEDED: {stale_issues} ---")
            repaired = steps_chain.invoke({
                "recipe_name": recipe_name,
                "original_ingredient_list": original_ingredient_list_str,
                "updated_db_ingredients": final_user_ingredients,
                "removed_names_str": removed_names_str
                    + "\n\nYOUR PREVIOUS DRAFT FAILED THIS CHECK — FIX THESE EXACT LINES:\n"
                    + "\n".join(stale_issues),
                "applied_modifications_str": applied_mods_str,
                "substitution_map": substitution_map_str,
                "instruction_str": instruction_str,
                "reply_language": reply_language,
            })
            remaining = _find_stale_references(repaired.steps, raw_phrases_list, current_names_for_check)
            if len(remaining) < len(stale_issues):
                steps_response = repaired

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

    # NEW: Fast-track simple digit selections to bypass local LLM translation overhead
    if clean_text.isdigit():
        print("--- FAST-TRACK: Input is a numerical selection, skipping translation ---")
        return {"user_language": normalize_language_code(state.get("user_language"))}

    # Prefer language from ChatRequest/WelcomeRequest; detection is fallback only
    client_language = state.get("user_language")

    try:
        predictions = lang_model.predict(clean_text)
        detected_lang_code = predictions[0][0].replace("__label__", "")
        detected_code = normalize_language_code(detected_lang_code)

        print(f"--- DETECTED LANGUAGE: {detected_code} ---")

        lang_code = (
            normalize_language_code(client_language)
            if client_language
            else detected_code
        )

        if detected_code == "en":
            return {"user_language": lang_code}

        prompt = f"Translate the following segment into English, without additional explanation.\n\n{last_user_message.content}"
        english_translation = translation_llm.invoke(prompt).content.strip()

        new_english_msg = HumanMessage(content=english_translation)
        delete_foreign_msg = RemoveMessage(id=last_user_message.id)

        return {
            "user_language": lang_code,
            "messages": [delete_foreign_msg, new_english_msg],
        }

    except Exception as e:
        print(f"ERROR IN PRE-TRANSLATION: {e}")
        return {"user_language": normalize_language_code(client_language)}


def translate_to_user_lang_node(state: SystemState):
    print("--- NODE: POST-TRANSLATION (ENGLISH TO USER) ---")

    lang_code = normalize_language_code(state.get("user_language"))
    lang_name = reply_language_name(lang_code)

    if lang_code == "en":
        print("--- NO TRANSLATION NEEDED ---")
        return {"messages": []}

    english_response = state["messages"][-1]

    prompt = (
        f"Translate the following segment into {lang_name}, "
        f"without additional explanation.\n\n{english_response.content}"
    )

    try:
        translated_result = translation_llm.invoke(prompt)

        delete_english_msg = RemoveMessage(id=english_response.id)
        final_translated_msg = AIMessage(content=translated_result.content)

        print(f"--- TRANSLATED RESPONSE TO {lang_code} ({lang_name}) SUCCESSFULLY ---")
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