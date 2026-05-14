import argparse
import pandas as pd
from tqdm import tqdm
import json

from parsing import ParsedIngredient, align_ingredients
from nlp_utils import BANNED_ITEMS
from config import (
    INPUT_RECIPES_CSV,
    INGREDIENTS_CSV,
    RECIPES_CSV,
    LOG_FILES
)
from map import ensure_mappings
from utils import (
    apply_adaptive_clamps,
    apply_state_correction,
    calculate_dietary_tags,
    compute_grams,
    parse_str,
    resolve_props,
    log_jsonl,
)


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=20000)
    parser.add_argument("--rebuild-mapping", action="store_true")
    return parser

def assemble_recipe(row_dict, id_map, name_to_id, registry, id_to_name):
    recipe = []

    # 1. Consume the pre-calculated, aligned iterator! No need to call align_ingredients again.
    aligned_pairs = row_dict["aligned_pairs"] 

    for raw, ner in aligned_pairs:
        clean_key = str(ner).lower().strip()

        if clean_key in BANNED_ITEMS or not clean_key:
            continue

        ing_id = id_map.get(clean_key, name_to_id.get(clean_key, 0))

        if ing_id == 0:
            log_jsonl(LOG_FILES["dropped_ing"], {
                "title": row_dict["title"],
                "ner": ner,
                "raw": raw,
                "reason": "Mapping Failed"
            })
            continue

        # 2. Parse the text ONCE.
        parsed_raw = ParsedIngredient(raw)

        props = resolve_props(clean_key, ing_id, registry)
        
        # 3. Pass the parsed object downward
        grams = compute_grams(parsed_raw, props, row_dict["title"])

        category = props.get("category", "produce_medium")
        mapped_name = id_to_name.get(ing_id, "Unknown")
        
        # 4. Pass the parsed object downward
        grams = apply_state_correction(parsed_raw, mapped_name, grams, category)

        recipe.append({
            "id": ing_id,
            "name": mapped_name,
            "grams": grams,
            "category": category,
        })

    if not recipe:
        log_jsonl(LOG_FILES["dropped_recipe"], {
            "title": row_dict["title"],
            "reason": "no valid ingredients",
        })
        return None

    mapped_json, estimated_servings = apply_adaptive_clamps(recipe)

    total_clamped = sum(item["total_grams"] for item in mapped_json)
    if (total_clamped / estimated_servings) > 1000:
        log_jsonl(LOG_FILES["suspicious"], {
            "title": row_dict["title"],
            "total_clamped": total_clamped,
            "estimated_servings": estimated_servings,
        })

    mapped_names = [item["mapped_name"] for item in mapped_json]
    dietary_tags = calculate_dietary_tags(row_dict.get("title", ""), mapped_names)

    return {
        "title": row_dict["title"],
        "ingredients": row_dict["ingredients"],
        "directions": row_dict["directions"],
        "ner": row_dict["NER"],
        "estimated_servings": estimated_servings,
        "mapped_ingredients": json.dumps(mapped_json),
        "dietary_restrictions": json.dumps(dietary_tags),
    }

async def run_processing(limit=20000, rebuild_mapping=False):
    print("Loading data...")
    ing_df = pd.read_csv(INGREDIENTS_CSV)
    recipe_df = pd.read_csv(INPUT_RECIPES_CSV).head(limit)

    id_to_name = dict(zip(ing_df.ID, ing_df.Name))
    name_to_id = {str(v).lower(): int(k) for k, v in id_to_name.items()}

    recipe_df["parsed_ner"] = recipe_df["NER"].apply(parse_str)
    recipe_df["parsed_ing"] = recipe_df["ingredients"].apply(parse_str)
    recipe_df["parsed_ner"] = recipe_df["parsed_ner"].apply(
        lambda lst: [str(x).lower().strip() for x in lst]
    )

    recipe_df["aligned_pairs"] = recipe_df.apply(
        lambda row: align_ingredients(row.parsed_ing, row.parsed_ner), axis=1
    )

    all_ner_pairs = set()
    for aligned in recipe_df["aligned_pairs"]:
        # FLIP the tuple from (raw, ner) to (ner, raw)
        for raw, ner in aligned:
            all_ner_pairs.add((ner, raw))

    id_map, registry = await ensure_mappings(
        list(all_ner_pairs),
        ing_df,
        rebuild=rebuild_mapping,
    )

    print("\nAssembling final recipes...")
    final_recipes = []

    for row in tqdm(recipe_df.itertuples(index=False), total=len(recipe_df), desc="Calculating nutrition"):
        row_dict = row._asdict()
        recipe = assemble_recipe(row_dict, id_map, name_to_id, registry, id_to_name)
        if recipe:
            final_recipes.append(recipe)

    df_out = pd.DataFrame(final_recipes)
    df_out["id"] = range(1, len(df_out) + 1)

    columns_order = [
        "id",
        "title",
        "ingredients",
        "directions",
        "ner",
        "estimated_servings",
        "mapped_ingredients",
        "dietary_restrictions",
    ]

    safe_columns = [c for c in columns_order if c in df_out.columns]
    df_out = df_out[safe_columns]
    df_out.to_csv(RECIPES_CSV, index=False)

    print(f"\nSuccess! Built {len(df_out)} recipes and saved to {RECIPES_CSV}")