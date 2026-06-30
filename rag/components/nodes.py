from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import small_llm, qdrant_client, lang_model, translation_llm, intent_llm_base
from .state import (
    SystemState, 
    StartIntent,
    ActiveRecipeIntent,
    RecipeConstraints, 
    RecipeSelection, 
    RecipeModifications, 
    IngredientSelection
)
from .tools import (
    search_ingredient_keyword, 
    search_ingredient_substitute, 
    calculate_nutrition,
    suggest_recipe
)
from .prompts import (
    routing_prompt, 
    extraction_prompt, 
    recipe_selection_prompt,
    discuss_prompt, 
    generation_prompt_title,
    generation_prompt_ingredients, 
    modification_prompt,
    modification_reasoning_prompt,
    modification_response_prompt, 
    long_summarization_prompt,
    short_summarization_prompt,
    ingredient_selection_prompt
)
from config import INGREDIENT_COLLECTION_NAME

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

def classify_intent_node(state: SystemState):
    print("--- NODE: CLASSIFYING INTENT ---")
    
    has_recipe = bool(state.get("current_recipe")) or bool(state.get("current_recipe_ingredients"))
    
    if has_recipe:
        schema = ActiveRecipeIntent
        instructions = """
        CRITICAL RULES (Active Recipe Loaded):
        1. 'suggest': User explicitly asks for a recipe, meal idea, or instructions on what to cook.
        2. 'modify': User wants to change an ingredient or alter the macros of the CURRENT active recipe.
        3. 'discuss': User is asking for cooking techniques, general food advice (e.g., "how to keep chicken juicy"), or nutrition facts without asking for a full recipe.
        4. 'clarify': Request is entirely vague (e.g., "I'm hungry").
        """
    else:
        schema = StartIntent
        instructions = """
        CRITICAL RULES (No Recipe Loaded):
        1. 'suggest': User explicitly asks for a recipe, meal idea, or instructions on what to cook.
        2. 'discuss': User is asking for cooking techniques, general food advice (e.g., "how to keep chicken juicy"), or nutrition facts without asking for a full recipe.
        3. 'clarify': Request is entirely vague (e.g., "I'm hungry").
        """
        
    chain = routing_prompt | intent_llm_base.with_structured_output(schema, strict=True)
    
    result = chain.invoke({
        "chat_history": state["messages"][-5:],
        "mode_instructions": instructions.strip()
    })
    
    print(f"--- ROUTED MODE: {result.mode} ---")
    print(f"--- ROUTED REASONING: {result.reasoning} ---")
    return {
        "mode": result.mode,
        "clarifying_question": getattr(result, "clarifying_question", None)
    }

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
    print("--- NODE: SELECTING BEST RECIPE (LLM RERANKER) ---")
    
    recipes = state.get("retrieved_recipes", [])
    if not recipes:
        return {"retrieved_recipes": []}
    
    if state.get("search_type") == "title":
        print(f"--- BYPASSING RERANKER (Title Match): {recipes[0].get('Recipe Name')} ---")
        return {"retrieved_recipes": recipes}

    options_list = []
    for i, r in enumerate(recipes):
        name = r.get('Recipe Name', '')
        
        raw_ings = r.get('ingredients', [])
        ing_str = ", ".join(raw_ings) if isinstance(raw_ings, list) else str(raw_ings)
        
        options_list.append(f"[{i}] {name}\n    Ingredients: {ing_str}")
        
    options_str = "\n\n".join(options_list)

    user_profile_str = str(state.get("user_profile", {}))

    chain = recipe_selection_prompt | small_llm.with_structured_output(RecipeSelection, strict=True)
    selection = chain.invoke({
        "options_str": options_str,
        "user_profile_str": user_profile_str,
        "chat_history": state["messages"][-3:] 
    })

    
    best_idx = selection.best_index if 0 <= selection.best_index < len(recipes) else 0
    selected_recipe = recipes.pop(best_idx)
    recipes.insert(0, selected_recipe)
    
    print(f"--- CHOSE RECIPE: {selected_recipe.get('Recipe Name')} ---")
    return {"retrieved_recipes": recipes}

def calculate_nutrition_node(state: SystemState):
    """
    1. Extracts recipe metadata.
    2. Uses LLM to estimate ALL ingredient weights based on instructions.
    3. Fetches nutrition and calculates totals.
    """

    print("--- NODE: INITIALIZING NUTRITION Calculation ---")

    if not state.get("retrieved_recipes") or len(state["retrieved_recipes"]) == 0:
        print("--- WARNING: No recipes found to calculate. Skipping to end. ---")
        return {
            "current_recipe": None,
            "total_nutrition": {}
        }
    
    recipe = state["retrieved_recipes"][0] 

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
    print("--- NODE: MODIFYING RECIPE ---")
    
    current_ingredients = state.get("current_recipe_ingredients", [])
    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded to modify!")]}

    recipe_name = state.get("current_recipe", {}).get("Recipe Name", "")

    ingredient_list_str = "\n".join([
        f"- {i.get('natural_name') or i.get('name', 'Unknown')} ({i['weight_grams']}g)" 
        for i in current_ingredients
    ])
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})
    
    reasoning_chain = modification_reasoning_prompt | small_llm
    reasoning_result = reasoning_chain.invoke({
        "recipe_name": recipe_name,
        "ingredient_list_str": ingredient_list_str,
        "current_calories": current_nutri.get("Calories (kcal)", 0),
        "current_protein": current_nutri.get("Protein (g)", 0),
        "current_carbs": current_nutri.get("Carbohydrates (g)", 0),
        "target_calories": state.get("target_calories", "N/A"),
        "target_protein": state.get("target_protein", "N/A"),
        "target_carbs": state.get("target_carbs", "N/A"),
        "chat_history": state["messages"][-3:]
    })
    modification_plan = reasoning_result.content
    print(f"--- MODIFICATION PLAN ---\n{modification_plan}")

    chain = modification_prompt | small_llm.with_structured_output(
        RecipeModifications, method="json_schema", strict=True
    )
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
        "chat_history": state["messages"][-3:]
    })
    
    updated_ingredients = current_ingredients.copy()
    
    # 1. Handle Removals FIRST
    for mod in mod_result.modifications:
        if mod.action in ["remove", "substitute"] and mod.old_ingredient_name:
            updated_ingredients = [
                ing for ing in updated_ingredients 
                if (ing.get('natural_name') or ing['name']).lower() != mod.old_ingredient_name.lower()
            ]

    # 2. Handle Reductions — keep ingredient, lower its weight
    for mod in mod_result.modifications:
        if mod.action == "reduce" and mod.old_ingredient_name:
            for ing in updated_ingredients:
                if (ing.get('natural_name') or ing['name']).lower() == mod.old_ingredient_name.lower():
                    original_weight = ing["weight_grams"]
                    # Use estimated_grams from schema if the model filled it in,
                    # otherwise default to halving the current weight
                    new_weight = float(mod.estimated_grams) if mod.estimated_grams > 0 else round(original_weight * 0.5, 1)
                    ing["weight_grams"] = round(new_weight, 1)
                    ing["nutrition"] = calculate_nutrition(ing.get("base_metadata", {}), ing["weight_grams"])
                    print(f"--- REDUCE: '{ing['name']}' {original_weight}g → {ing['weight_grams']}g ---")
                    break

    # 3. Handle Additions/Substitutions utilizing the DUAL-TOOL split
    for mod in mod_result.modifications:
        if mod.action in ["add", "substitute"] and mod.new_ingredient_query:
            
            if mod.search_strategy == "exact_keyword":
                search_results = search_ingredient_keyword.invoke({"keyword": mod.new_ingredient_query, "k": 3})
            else:
                search_results = search_ingredient_substitute.invoke({"query": mod.new_ingredient_query, "k": 3})
            
            if search_results:
                options_str = "\n".join([
                    f"[{idx}] {res['metadata'].get('Natural Name', res['name'])}"
                    for idx, res in enumerate(search_results)
                ])
                
                # LLM picks the best match from the chosen tool's results
                selector_chain = ingredient_selection_prompt | small_llm.with_structured_output(IngredientSelection, strict=True)
                selection = selector_chain.invoke({
                    "new_ingredient_query": mod.new_ingredient_query,
                    "recipe_name": state.get("current_recipe", {}).get("Recipe Name", ""),
                    "options_str": options_str
                })
                
                chosen_index = selection.best_index
                if chosen_index == -1 or not (0 <= chosen_index < len(search_results)):
                    print(f"--- SELECTOR: No valid match for '{mod.new_ingredient_query}', skipping ---")
                    continue
                new_item = search_results[chosen_index]
                
                active_diet = state.get("diet") or state.get("user_profile", {}).get("diet")
                if active_diet:
                    DIET_TAG_MAP = {
                        "Vegan": "Vegan",
                        "Vegetarian": "Vegetarian",
                        "Pescetarian": "Pescetarian",
                        "Gluten Free": "Gluten Free",
                        "Dairy Free": "Dairy Free",
                        "Nut Free": "Nut Free",
                    }
                    required_tag = DIET_TAG_MAP.get(active_diet)
                    if required_tag:
                        chosen = None
                        for candidate in search_results:
                            tags = candidate["metadata"].get("dietary_tags", [])
                            if required_tag in tags:
                                chosen = candidate
                                print(f"--- DIET CHECK: '{candidate['name']}' has tag '{required_tag}' ---")
                                break
                        if chosen:
                            new_item = chosen
                        else:
                            print(f"--- DIET CHECK: No compliant ingredient found for '{active_diet}', skipping ---")
                            continue

                new_nutrition = calculate_nutrition(new_item["metadata"], float(mod.estimated_grams))
                
                updated_ingredients.append({
                    "name": new_item["name"],
                    "natural_name": new_item["metadata"].get("Natural Name", new_item["name"]),  # ← add this
                    "weight_grams": mod.estimated_grams,
                    "nutrition": new_nutrition,
                    "base_metadata": new_item["metadata"]
                })

    # 3. Recalculate Totals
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
        "total_nutrition": final_totals
    }

def generate_response_node(state: SystemState):
    """Generate LLM's respond based on current mode"""

    mode = state.get("mode")

    if mode == "clarify":
        question = state.get("clarifying_question", "I'd love to help! To get us started, are we looking for something to eat, something to drink, or planning for a get-together?")
        return {"messages": [AIMessage(content=question)]}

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
        return {"messages": [response]}

    current_recipe = state.get("current_recipe")
    if not current_recipe:
        error_msg = "I searched my pantry, but I couldn't find a recipe that fits those specific criteria! Could we try a different cuisine or maybe a different main ingredient?"
        return {"messages": [AIMessage(content=error_msg)]}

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
        chain = modification_response_prompt | small_llm
        
        # 2. Grab the modified database names
        current_ingredients = state.get("current_recipe_ingredients", [])
        updated_db_ingredients = "\n".join([
            f"- {ing.get('natural_name', ing['name'])} ({ing['weight_grams']}g)"
            for ing in current_ingredients
        ])
        
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": current_recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "original_ingredient_list_str": original_ingredient_list_str,
            "updated_db_ingredients": updated_db_ingredients,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
    elif search_type == "ingredients":
        chain = generation_prompt_ingredients | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": current_recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
        
    else:
        chain = generation_prompt_title | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": current_recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
    return {"messages": [response]}

def summarize_memory_node(state: SystemState):
    print("--- NODE: SUMMARIZING MEMORY & EXTRACTING PROFILE ---")
    
    messages = state["messages"]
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

    # --- 2. Short-term compression (only when history is long enough) ---
    if len(messages) <= 6:
        return {"user_profile": current_profile}

    messages_to_compress = messages[:-2]  # keep the last exchange intact
    history_text_full = "\n".join([f"{m.type}: {m.content}" for m in messages_to_compress])

    compression_chain = short_summarization_prompt | small_llm
    compressed = compression_chain.invoke({"history_text": history_text_full})

    summary_message = SystemMessage(
        content=f"Summary of previous conversation:\n{compressed.content}"
    )

    delete_commands = [RemoveMessage(id=m.id) for m in messages_to_compress]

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