"""Serving clamps used after USDA portions resolve grams."""

CATEGORY_MAX_PER_SERVING = {
    "grain": 200,
    "noodle": 150,
    "liquid": 400,
    "oil": 25,
    "spice": 15,
    "herb": 30,
    "wrapper": 100,
    "powder": 100,
    "produce_small": 100,
    "produce_medium": 250,
    "produce_large": 500,
    "meat": 250,
    "sauce_condiment": 60,
}

LIQUID_CATEGORIES = frozenset({"liquid", "oil", "sauce_condiment"})
SOLID_GRAMS_PER_SERVING = 350
MAX_ESTIMATED_SERVINGS = 12
