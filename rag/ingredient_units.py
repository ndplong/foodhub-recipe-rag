"""Density defaults used when assembling mapped_ingredients grams."""

DEFAULT_PROPS = {
    "category": "produce_medium",
    "cup": 240,
    "piece": 100,
    "container": 400,
    "can": 400,
    "bottle": 500,
    "package": 500,
    "box": 500,
    "unquantified": 10,
}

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

CATEGORY_DEFAULTS = {
    "grain": {"cup": 150, "piece": 50, "container": 400, "can": 330, "bottle": 350, "package": 500, "box": 500, "unquantified": 50},
    "noodle": {"cup": 100, "piece": 75, "container": 300, "can": 330, "bottle": 330, "package": 200, "box": 200, "unquantified": 75},
    "liquid": {"cup": 200, "piece": 200, "container": 500, "can": 330, "bottle": 500, "package": 250, "box": 1000, "unquantified": 30},
    "oil": {"cup": 210, "piece": 20, "container": 500, "can": 330, "bottle": 1000, "package": 500, "box": 500, "unquantified": 20},
    "spice": {"cup": 120, "piece": 5, "container": 50, "can": 50, "bottle": 50, "package": 10, "box": 100, "unquantified": 5},
    "herb": {"cup": 20, "piece": 2, "container": 50, "can": 30, "bottle": 30, "package": 50, "box": 60, "unquantified": 10},
    "wrapper": {"cup": 50, "piece": 10, "container": 200, "can": 50, "bottle": 50, "package": 300, "box": 200, "unquantified": 20},
    "powder": {"cup": 120, "piece": 10, "container": 300, "can": 330, "bottle": 250, "package": 400, "box": 450, "unquantified": 15},
    "produce_small": {"cup": 100, "piece": 5, "container": 150, "can": 330, "bottle": 250, "package": 150, "box": 200, "unquantified": 15},
    "produce_medium": {"cup": 150, "piece": 100, "container": 400, "can": 330, "bottle": 250, "package": 500, "box": 500, "unquantified": 100},
    "produce_large": {"cup": 150, "piece": 800, "container": 800, "can": 330, "bottle": 250, "package": 800, "box": 1000, "unquantified": 200},
    "meat": {"cup": 225, "piece": 100, "container": 300, "can": 100, "bottle": 350, "package": 300, "box": 500, "unquantified": 100},
    "sauce_condiment": {"cup": 240, "piece": 15, "container": 300, "can": 330, "bottle": 500, "package": 20, "box": 400, "unquantified": 15},
}
