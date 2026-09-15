import argparse

from config import (
    INGREDIENTS_CSV,
    RECIPE_COLLECTION_NAME,
    RECIPE_TRANSLATIONS_CSV,
    RECIPES_CSV,
)
from rag.ing import ingest_collection, ingest_ingredients, ingest_recipe_translations


def build_parser():
    parser = argparse.ArgumentParser(description="FoodHub Text RAG data utilities")
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Ingest recipes.csv + ingredients.csv + recipe translations into Qdrant",
    )
    parser.add_argument(
        "--ingest-recipes",
        action="store_true",
        help="Ingest only the recipes collection",
    )
    parser.add_argument(
        "--ingest-ingredients",
        action="store_true",
        help="Ingest only the ingredients collection from ingredients.csv",
    )
    parser.add_argument(
        "--ingest-translations",
        action="store_true",
        help="Ingest only recipe_translations.csv into the recipe_translations collection",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if not any(
        [
            args.ingest,
            args.ingest_recipes,
            args.ingest_ingredients,
            args.ingest_translations,
        ]
    ):
        parser.print_help()
        print("\nExample: python pipeline.py --ingest")
        return

    if args.ingest or args.ingest_recipes:
        ingest_collection(RECIPE_COLLECTION_NAME, RECIPES_CSV, doc_type="recipe")

    if args.ingest or args.ingest_ingredients:
        ingest_ingredients(INGREDIENTS_CSV)

    if args.ingest or args.ingest_translations:
        ingest_recipe_translations(RECIPE_TRANSLATIONS_CSV)


if __name__ == "__main__":
    main()
