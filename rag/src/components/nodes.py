from langchain_core.messages import SystemMessage, AIMessage, RemoveMessage, HumanMessage
from .models import *
from .state import SystemState, RecipeModifications, IngredientSelection
from .tools import *
from .prompts import *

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

def extract_intent_node(state: SystemState):
    print("--- NODE: EXTRACTING INTENT ---")
    has_recipe = bool(state.get("current_recipe") or state.get("current_recipe_ingredients"))

    clarifying_question = "I'd love to help! To get us started, are we looking for something to eat, something to drink, or planning for a get-together?"

    # modify_rule_block = """
    #         * 'modify': The user is asking to change, substitute, add, or remove an ingredient in an existing recipe.
    # """ if has_recipe else ""
    
    if has_recipe:
        print("--- USING ACTIVE RECIPE SCHEMA ---")
        chain = intent_prompt | active_intent_llm
    else:
        print("--- USING START SCHEMA ---")
        chain = intent_prompt | start_intent_llm
    
    # intent_result = chain.invoke({"chat_history": state["messages"], "modify_rule_block": modify_rule_block})
    intent_result = chain.invoke({"chat_history": state["messages"]})
                                 
    search_query = intent_result.search_query
    
    if intent_result.mode == "suggest" and not search_query.strip():
        search_query = state["messages"][-1].content

    print(f"--- EXTRACTED MODE: {intent_result.mode} ---")
    print(f"--- SEARCH QUERY: {intent_result.search_query} ---")
    print(f"--- Final SEARCH QUERY: {search_query} ---")
    print(f"--- BEVERAGE: {intent_result.beverage} ---")
    print(f"--- DIET: {intent_result.diet} ---")
        
    return {
        "mode": intent_result.mode,
        "search_query": search_query,
        "beverage": intent_result.beverage,
        "diet": intent_result.diet,
        "clarifying_question": intent_result.clarifying_question or clarifying_question
    }
    
def retrieve_recipes_node(state: dict):
    """Executes a semantic search in Qdrant applying the extracted filters with cross-encoder reranking."""
    
    print("--- RETRIEVING RECIPES ---")

    query = state.get("search_query", "")
    beverage = state.get("beverage", None)
    diet = state.get('diet', None)
    
    results = suggest_recipe.invoke({
        "search_query": query, 
        "beverage": beverage,
        "diet": diet,
        "k": 5,
    })
    
    # print(f"Search result: \n" + "\n".join([r.get("content", "") for r in results]))

    return {
        "retrieved_recipes": results
    }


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

def modify_recipe_node(state: SystemState):
    print("--- NODE: MODIFYING RECIPE ---")
    
    current_ingredients = state.get("current_recipe_ingredients", [])
    if not current_ingredients:
        return {"messages": [AIMessage(content="No recipe loaded!")]}

    ingredient_list_str = "\n".join([f"- {ing['name']} ({ing['weight_grams']}g)" for ing in current_ingredients])
    
    # 1. Ask LLM for the list of modifications
    chain = modification_prompt | small_llm.with_structured_output(RecipeModifications, method="json_schema", strict=True)
    mod_result = chain.invoke({
        "ingredient_list_str": ingredient_list_str,
        "chat_history": state["messages"]
    })
    
    updated_ingredients = current_ingredients.copy()
    
    # 2. Handle Removals FIRST
    for mod in mod_result.modifications:
        if mod.action in ["remove", "substitute"] and mod.old_ingredient_name:
            updated_ingredients = [
                ing for ing in updated_ingredients 
                if ing['name'].lower() != mod.old_ingredient_name.lower()
            ]
            
    # 3. Gather all New Ingredients for a BATCH search
    additions = [mod for mod in mod_result.modifications if mod.action in ["add", "substitute"] and mod.new_ingredient_query]
    
    if additions:
        queries = [mod.new_ingredient_query for mod in additions]

        current_diet = state.get("diet")
        
        batch_results = search_ingredients.invoke({
            "queries": queries, 
            "diet": current_diet, 
            "k": 5
        })
        
        # 4. Loop through the batch results to let the LLM pick the best match
        for i, mod in enumerate(additions):
            search_results = batch_results[i]
            
            if search_results:
                options_str = "\n".join([f"[{idx}] {res['name']}" for idx, res in enumerate(search_results)])
                
                selector_chain = ingredient_selection_prompt | small_llm.with_structured_output(IngredientSelection, method="json_schema", strict=True)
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

    # 5. Recalculate Totals (unchanged)
    grand_totals = {}
    for ing in updated_ingredients:
        for key, value in ing.get("nutrition", {}).items():
            if isinstance(value, (int, float)):
                grand_totals[key] = grand_totals.get(key, 0.0) + value
                
    recipe = state.get("current_recipe", {})
    servings = recipe.get("estimated_servings", 1)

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
        # Fallback if it's flat
        for k, v in nutri.items():
            formatted_nutri_lines.append(f"- {k}: {v}")
            
    full_nutrition_context = "\n".join(formatted_nutri_lines)

    # 1. Grab the original strings (for the measurements)
    raw_ingredients = recipe.get("ingredients", [])
    original_ingredient_list_str = "\n".join([f"- {ing}" for ing in raw_ingredients])

    if state.get("mode") == "modify":
        chain = modification_response_prompt | small_llm
        
        # 2. Grab the modified database names (to prevent hallucinations)
        current_ingredients = state.get("current_recipe_ingredients", [])
        updated_db_ingredients = "\n".join([f"- {ing['name']} ({ing['weight_grams']}g)" for ing in current_ingredients])
        
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "original_ingredient_list_str": original_ingredient_list_str, # Pass original
            "updated_db_ingredients": updated_db_ingredients,
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
    else:
        chain = generation_prompt | small_llm
        response = chain.invoke({
            "recipe_name": recipe_name,
            "servings": recipe.get("estimated_servings", 1),
            "full_nutrition_context": full_nutrition_context,
            "ingredient_list_str": original_ingredient_list_str, # Use original for standard suggestions
            "instruction_str": instruction_str,
            "chat_history": state["messages"][-5:] 
        })
    # print(f"👨‍🍳 CHEF AI SAYS:\n{response.content}")
    return {"messages": [response]}

def summarize_memory_node(state: SystemState):
    """Compresses old conversation history into a single SystemMessage."""
    
    print("--- NODE: SUMMARIZING MEMORY ---")
    
    messages = state["messages"]
    
    if len(messages) <= 6:
        return {"messages": []} 
        
    messages_to_summarize = messages[:-2]
    
    history_text = "\n".join([f"{m.type}: {m.content}" for m in messages_to_summarize])
    
    chain = summarization_prompt | small_llm
    
    response = chain.invoke({"history_text": history_text})
    
    summary_message = SystemMessage(
        content=f"Summary of previous conversation: {response.content}"
    )
    
    delete_commands = [RemoveMessage(id=m.id) for m in messages_to_summarize]
    
    print(f"--- MEMORY COMPRESSED ---")
    print(f"Old Message Count: {len(messages)}")
    print(f"New Summary Generated: {response.content}")
    print(f"Messages Deleted: {len(delete_commands)}")
    print(f"-------------------------")

    return {"messages": delete_commands + [summary_message]}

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