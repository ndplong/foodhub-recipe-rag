from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import small_llm, qdrant_client, lang_model, translation_llm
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
    calculate_ingredient_nutrition,
    suggest_recipe
)
from .prompts import (
    routing_prompt, 
    extraction_prompt, 
    recipe_selection_prompt, 
    generation_prompt_title,
    generation_prompt_ingredients, 
    modification_prompt, 
    modification_response_prompt, 
    summarization_prompt, 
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
        1. 'suggest': User names a food, dish, or asks for a NEW recipe.
        2. 'modify': User wants to change an ingredient or alter the macros of the CURRENT active recipe.
        3. 'discuss': User is asking general nutrition/food questions.
        4. 'clarify': Request is entirely vague (e.g., "I'm hungry").
        """
    else:
        schema = StartIntent
        instructions = """
        CRITICAL RULES (No Recipe Loaded):
        1. 'suggest': User names a food, dish, or explicitly asks for a recipe.
        2. 'discuss': User is asking general nutrition/food questions.
        3. 'clarify': Request is entirely vague (e.g., "I'm hungry").
        """
        
    chain = routing_prompt | small_llm.with_structured_output(schema, strict=True)
    
    result = chain.invoke({
        "chat_history": state["messages"],
        "mode_instructions": instructions.strip()
    })
    
    print(f"--- ROUTED MODE: {result.mode} ---")
    return {
        "mode": result.mode,
        "clarifying_question": getattr(result, "clarifying_question", None)
    }

def extract_constraints_node(state: SystemState):
    print("--- NODE: EXTRACTING CONSTRAINTS ---")
    
    user_profile_str = str(state.get("user_profile", {}))
    
    chain = extraction_prompt | small_llm.with_structured_output(RecipeConstraints, strict=True)
    result = chain.invoke({
        "chat_history": state["messages"],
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
        "target_carbs": result.target_carbs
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
    
    chain = recipe_selection_prompt | small_llm.with_structured_output(RecipeSelection, strict=True)
    selection = chain.invoke({
        "options_str": options_str,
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
        # Optimized: retrieve only the needed ingredient records
        retrieved_points = qdrant_client.retrieve(
            collection_name=INGREDIENT_COLLECTION_NAME,
            ids=ingredient_ids
        )
        db_ingredients = {point.id: point.payload for point in retrieved_points}

    # 3. Calculate based on the grams provided in the recipe metadata
    for ing_data in mapped_ingredients:
        ing_id = ing_data.get("mapped_id")
        # Use the grams directly from our new ingestion schema
        grams = ing_data.get("grams_per_serving", 0)

        if ing_id in db_ingredients:
            payload = db_ingredients[ing_id]
            # print(f"\n--- PAYLOAD FOR {payload.get('Name')} ---")
            # print(payload.keys())
            # Call your existing tool
            calc_nutri = calculate_ingredient_nutrition.invoke({
                "base_metadata": payload,
                "weight_in_grams": float(grams)
            })
            # print(f"--- TOOL RETURNED: {calc_nutri} ---")
            full_breakdown.append({
                "name": payload.get("Name"),
                "weight_grams": grams,
                "nutrition": calc_nutri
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
        "total_nutrition": final_totals # Now contains both total and per-serving
    }

def scale_recipe_node(state: SystemState):
    print("--- NODE: AUTO-SCALING MACROS ---")
    
    target_cal = state.get("target_calories")
    target_pro = state.get("target_protein")
    
    # If no targets requested, skip scaling
    if not target_cal and not target_pro:
        return state 
        
    current_nutri = state["total_nutrition"].get("per_serving", {})
    current_cal = current_nutri.get("Calories (kcal)", 0)
    current_pro = current_nutri.get("Protein (g)", 0)
    
    if current_cal == 0: 
        return state
        
    multiplier = 1.0
    if target_cal:
        multiplier = min(multiplier, target_cal / current_cal)
    if target_pro:
        # Prevent massive protein scaling if it blows out calories entirely
        pro_multiplier = target_pro / (current_pro if current_pro > 0 else 1)
        multiplier = max(multiplier, pro_multiplier)
        
    print(f"--- CALCULATED MULTIPLIER: {round(multiplier, 2)} ---")
        
    # If the multiplier is too extreme, mathematical scaling failed. We must substitute ingredients.
    if multiplier > 1.5 or multiplier < 0.6:
        print("--- SCALING FAILED: ROUTING TO MODIFICATION ENGINE ---")
        return {"mode": "modify"} # Force the router to trigger modification
        
    # Otherwise, apply the scaling!
    updated_ingredients = []
    grand_totals = {}
    
    for ing in state["current_recipe_ingredients"]:
        new_weight = ing["weight_grams"] * multiplier
        new_nutrition = calculate_ingredient_nutrition.invoke({
            "base_metadata": ing["nutrition"], 
            "weight_in_grams": new_weight
        })
        updated_ingredients.append({
            "name": ing["name"],
            "weight_grams": round(new_weight, 1),
            "nutrition": new_nutrition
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

    ingredient_list_str = "\n".join([f"- {ing['name']} ({ing['weight_grams']}g)" for ing in current_ingredients])
    
    current_nutri = state.get("total_nutrition", {}).get("per_serving", {})
    
    chain = modification_prompt | small_llm.with_structured_output(RecipeModifications, method="json_schema", strict=True)
    mod_result = chain.invoke({
        "ingredient_list_str": ingredient_list_str,
        "target_calories": state.get("target_calories", "N/A"),
        "target_protein": state.get("target_protein", "N/A"),
        "target_carbs": state.get("target_carbs", "N/A"),
        "current_calories": current_nutri.get("Calories (kcal)", 0),
        "current_protein": current_nutri.get("Protein (g)", 0),
        "current_carbs": current_nutri.get("Carbohydrates (g)", 0),
        "chat_history": state["messages"]
    })
    
    updated_ingredients = current_ingredients.copy()
    
    # 1. Handle Removals FIRST
    for mod in mod_result.modifications:
        if mod.action in ["remove", "substitute"] and mod.old_ingredient_name:
            updated_ingredients = [
                ing for ing in updated_ingredients 
                if ing['name'].lower() != mod.old_ingredient_name.lower()
            ]
            
    # 2. Handle Additions/Substitutions utilizing the DUAL-TOOL split
    for mod in mod_result.modifications:
        if mod.action in ["add", "substitute"] and mod.new_ingredient_query:
            
            # Route to the correct Qdrant search tool
            if mod.search_strategy == "exact_keyword":
                search_results = search_ingredient_keyword.invoke({"keyword": mod.new_ingredient_query, "k": 3})
            else:
                search_results = search_ingredient_substitute.invoke({"query": mod.new_ingredient_query, "k": 3})
            
            if search_results:
                options_str = "\n".join([f"[{idx}] {res['name']}" for idx, res in enumerate(search_results)])
                
                # LLM picks the best match from the chosen tool's results
                selector_chain = ingredient_selection_prompt | small_llm.with_structured_output(IngredientSelection, strict=True)
                selection = selector_chain.invoke({
                    "new_ingredient_query": mod.new_ingredient_query,
                    "recipe_name": state.get("current_recipe", {}).get("Recipe Name", ""),
                    "options_str": options_str
                })
                
                chosen_index = selection.best_index if 0 <= selection.best_index < len(search_results) else 0
                new_item = search_results[chosen_index]
                
                new_nutrition = calculate_ingredient_nutrition.invoke({
                    "base_metadata": new_item["metadata"],
                    "weight_in_grams": float(mod.estimated_grams)
                })
                
                updated_ingredients.append({
                    "name": new_item["name"],
                    "weight_grams": mod.estimated_grams,
                    "nutrition": new_nutrition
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

    print("--- NODE: GENERATING RESPONSE ---")

    if state.get("mode") == "clarify":
        question = state.get("clarifying_question", "I'd love to help! To get us started, are we looking for something to eat, something to drink, or planning for a get-together?")
        return {"messages": [AIMessage(content=question)]}

    recipe = state.get("current_recipe")
    if not recipe:
        error_msg = "I searched my pantry, but I couldn't find a recipe that fits those specific criteria! Could we try a different cuisine or maybe a different main ingredient?"
        return {"messages": [AIMessage(content=error_msg)]}

    recipe = state.get("current_recipe")
    recipe_name = recipe.get("Recipe Name", "Delicious Dish")
    raw_directions = recipe.get("directions", [])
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
    raw_ingredients = recipe.get("ingredients", [])
    original_ingredient_list_str = "\n".join([f"- {ing}" for ing in raw_ingredients])

    search_type = state.get("search_type", "title")

    if state.get("mode") == "modify":
        chain = modification_response_prompt | small_llm
        
        # 2. Grab the modified database names)
        current_ingredients = state.get("current_recipe_ingredients", [])
        updated_db_ingredients = "\n".join([f"- {ing['name']} ({ing['weight_grams']}g)" for ing in current_ingredients])
        
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": recipe.get("estimated_servings", 1),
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
            "servings": recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
        
    else: # search_type == "title"
        chain = generation_prompt_title | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
    # print(f"AI SAYS:\n{response.content}")
    return {"messages": [response]}

def summarize_memory_node(state: SystemState):
    print("--- NODE: SUMMARIZING MEMORY & EXTRACTING PROFILE ---")
    
    messages = state["messages"]
    
    # 1. Update Long-Term Profile
    history_text_recent = "\n".join([f"{m.type}: {m.content}" for m in messages[-4:]])
    chain = summarization_prompt | small_llm
    profile_update = chain.invoke({"history_text": history_text_recent})
    
    current_profile = state.get("user_profile", {})
    # Storing the LLM's observation in the profile dict
    current_profile["preferences"] = profile_update.content 
    
    # 2. Short-Term Compression
    if len(messages) <= 6:
        return {"user_profile": current_profile} 
        
    messages_to_summarize = messages[:-2]
    history_text_full = "\n".join([f"{m.type}: {m.content}" for m in messages_to_summarize])
    
    summary_message = SystemMessage(
        content=f"Summary of previous conversation: {history_text_full[-300:]}"
    )
    
    delete_commands = [RemoveMessage(id=m.id) for m in messages_to_summarize]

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
        
        # MAP THE CODE TO THE FULL NAME
        full_lang_name = FASTTEXT_LANG_MAP.get(detected_lang_code, detected_lang_code)
        
        print(f"--- DETECTED LANGUAGE: {full_lang_name} ({detected_lang_code}) ---")
        
        if detected_lang_code == 'en':
            return {"user_language": "English"}
            
        # 1. Translate to English using Tencent/Qwen
        prompt = f"Translate the following segment into English, without additional explanation.\n\n{last_user_message.content}"
        english_translation = translation_llm.invoke(prompt).content.strip()
        
        # 2. Create a brand new HumanMessage pretending the user spoke English
        new_english_msg = HumanMessage(content=english_translation)
        
        # 3. Queue the original foreign message for deletion!
        delete_foreign_msg = RemoveMessage(id=last_user_message.id)
        
        # 4. Return BOTH the delete command and the new message (Saving the FULL string)
        return {
            "user_language": full_lang_name, 
            "messages": [delete_foreign_msg, new_english_msg]
        }

    except Exception as e:
        print(f"❌ ERROR IN PRE-TRANSLATION: {e}")
        return {"user_language": "English"}


def translate_to_user_lang_node(state: SystemState):
    print("--- NODE: POST-TRANSLATION (ENGLISH TO USER) ---")
    
    user_language = state.get("user_language", "English")
    
    # If the user spoke English, we skip this step!
    if user_language.lower() == "english":
        print("--- NO TRANSLATION NEEDED ---")
        return {"messages": []}
        
    # Grab the English recipe response that your generate_response_node just created
    english_response = state["messages"][-1]
    
    prompt = f"Translate the following segment into {user_language}, without additional explanation.\n\n{english_response.content}"
    
    try:
        translated_result = translation_llm.invoke(prompt)
        
        # We need to DELETE the English message from the state and REPLACE it with the translated one!
        delete_english_msg = RemoveMessage(id=english_response.id)
        final_translated_msg = AIMessage(content=translated_result.content)
        
        print(f"--- TRANSLATED RESPONSE TO {user_language.upper()} SUCCESSFULLY ---")
        return {"messages": [delete_english_msg, final_translated_msg]}
        
    except Exception as e:
        print(f"❌ ERROR IN POST-TRANSLATION: {e}")
        return {"messages": []} # Failsafe: just show them the English version if it crashes