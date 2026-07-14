import argparse

from config import INGREDIENT_COLLECTION_NAME, RECIPE_COLLECTION_NAME, RECIPES_CSV
from rag.ing import ingest_collection, ingest_ingredients_from_recipes


def build_parser():
    parser = argparse.ArgumentParser(description="FoodHub Text RAG data utilities")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest recipes.csv into Qdrant (recipes + ingredients collections)",
    )
    parser.add_argument(
        "--ingest-recipes",
        action="store_true",
        help="Ingest only the recipes collection",
    )
    parser.add_argument(
        "--ingest-ingredients",
        action="store_true",
        help="Ingest only the ingredients collection from mapped_ingredients",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not any([args.ingest, args.ingest_recipes, args.ingest_ingredients]):
        parser.print_help()
        print("\nExample: python pipeline.py --ingest")
        return

    if args.ingest or args.ingest_recipes:
        ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")

    if args.ingest or args.ingest_ingredients:
        ingest_ingredients_from_recipes(RECIPES_CSV)


if __name__ == "__main__":
    main()
