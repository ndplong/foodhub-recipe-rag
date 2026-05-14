import asyncio
import os
import re
from fastembed.rerank.cross_encoder import TextCrossEncoder
from openai import AsyncOpenAI
import spacy

from config import (
    CACHE_DIR,
    OUTPUT_DIR,
    LOG_DIR,
    RERANKER_MODEL_NAME,
)

LEMMA = spacy.load("en_core_web_sm", disable=["parser", "ner"])

MAX_CONCURRENT = 19
semaphore = asyncio.Semaphore(MAX_CONCURRENT)

SAVE_INTERVAL = 500

STANDARD_ABSOLUTE_WEIGHTS = {
    "dash": 0.6,
    "pinch": 0.3,
    "smidgen": 0.1,
    "drop": 0.05,
    "stick": 113.4,
}

UNIT_NORMALIZATION = {
    r"\b(c|c\.|cups?)\b": "cup",
    r"\b(tbsp|tbsp\.|tbs|tablespoons?)\b": "tablespoon",
    r"\b(tsp|tsp\.|teaspoons?)\b": "teaspoon",
    r"\b(qt|qt\.|quarts?)\b": "quart",
    r"\b(pt|pt\.|pints?)\b": "pint",
    r"\b(gal|gal\.|gallons?)\b": "gallon",
    r"\b(oz|oz\.|ounce|ounces)\b": "ounce",
    r"\b(lb|lb\.|pound|pounds)\b": "pound",
    r"\b(g|g\.|gram|grams)\b": "gram",
    r"\b(kg|kg\.|kilogram|kilograms|kilo|kilos)\b": "kilogram",
    r"\b(ml|milliliter|milliliters|millilitres)\b": "milliliter",
    r"\b(l|liter|liters|litres)\b": "liter",
    r"\b(fl\s?oz|fluid\sounces?)\b": "fluid_ounce",
    r"\b(cloves?)\b": "clove",
    r"\b(slices?)\b": "slice",
    r"\b(cans?|tins?)\b": "can",
    r"\b(bottles?)\b": "bottle",
    r"\b(head|heads)\b": "piece",
    r"\b(bunch|bunches)\b": "piece",
    r"\b(sprigs?|stalks?|ribs?|sheets?|squares?|pcs?|pieces?)\b": "piece",
    r"\b(pkg|pkg\.|packages?|packaged|packets?|pkts?|bags?|sacks?|envelopes?)\b": "package",
    r"\b(box|boxes|cartons?)\b": "box",
    r"\b(containers?|jars?|tubs?)\b": "container",
    r"\b(pinch|pinches)\b": "pinch",
    r"\b(dash|dashes)\b": "dash",
    r"\b(drop|drops)\b": "drop",
    r"\b(stick|sticks)\b": "stick",
    r"\b(smidgen|smidgens)\b": "smidgen",
}

VOLUME_MULTIPLIERS = {
    "cup": 1.0,
    "tablespoon": 0.0625,
    "teaspoon": 0.02083,
    "quart": 4.0,
    "pint": 2.0,
    "fluid_ounce": 0.125,
    "liter": 4.22675,
    "gallon": 16.0,
    "milliliter": 0.00422675,
}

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
    "sauce_condiment": 60    
}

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
    "sauce_condiment": {"cup": 240, "piece": 15, "container": 300, "can": 330, "bottle": 500, "package": 20, "box": 400, "unquantified": 15}
}
DIET_RULES = {
    "meat": re.compile(r"\b(beef|pork|chicken|turkey|lamb|duck|bacon|sausage|ham|veal|prosciutto|gelatin|broth|stock)\b", re.IGNORECASE),
    "seafood": re.compile(r"\b(fish|salmon|tuna|shrimp|crab|lobster|scallop|oyster|clam|anchovy|cod|trout|mussel)\b", re.IGNORECASE),
    "dairy": re.compile(r"\b(cheese|milk|butter|cream|yogurt|whey|ghee|parmesan|cheddar|mozzarella)\b", re.IGNORECASE),
    "dairy_safe": re.compile(r"\b(peanut butter|almond butter|apple butter|cocoa butter|coconut milk|almond milk|soy milk|oat milk|cream of tartar)\b", re.IGNORECASE),
    "egg": re.compile(r"\b(egg|eggs|mayonnaise|mayo)\b", re.IGNORECASE),
    "egg_safe": re.compile(r"\b(eggplant)\b", re.IGNORECASE),
    "gluten": re.compile(r"\b(wheat|barley|rye|malt|flour|soy sauce|pasta|spaghetti|macaroni|noodles)\b", re.IGNORECASE),
    "gluten_safe": re.compile(r"\b(almond flour|coconut flour|rice flour|corn flour|tamari)\b", re.IGNORECASE),
    "nut": re.compile(r"\b(almond|cashew|pecan|walnut|pistachio|macadamia|hazelnut|peanut|pine nut)\b", re.IGNORECASE),
    "nut_safe": re.compile(r"\b(water chestnut|coconut|nutmeg|butternut)\b", re.IGNORECASE),
    "honey": re.compile(r"\b(honey)\b", re.IGNORECASE),
    "alcohol": re.compile(r"\b(wine|beer|liquor|vodka|rum|tequila|whiskey|gin|bourbon|champagne|prosecco)\b", re.IGNORECASE),
    "alcohol_safe": re.compile(r"\b(cake|pie|cookie|bread|sauce|marinade|glaze|stew|roast|chicken|beef|pork|batter|vinaigrette|dressing)\b", re.IGNORECASE),
    "beverage": re.compile(r"\b(water|juice|tea|coffee|soda|lemonade|smoothie|drink)\b", re.IGNORECASE),
    "beverage_safe": re.compile(r"\b(cake|pie|cookie|tart|bread|muffin|scone|biscuit|salad|chestnut|melon|cress|extract|powder|bean|leaf|leaves|rub|ice cream|candy|glaze)\b", re.IGNORECASE),
}

BYPASS_MAPPING = {
    # === POWDERS (Dry baking goods, starches, ground spices) ===
    "flour": "powder",
    "sugar": "powder",
    "salt": "powder",
    "baking powder": "powder",
    "baking soda": "powder",
    "yeast": "powder",
    "cornstarch": "powder",
    "starch": "powder",
    "cocoa": "powder",
    "cocoa powder": "powder",
    "matcha": "powder",
    "protein powder": "powder",

    # === OILS & FATS (Pure fats) ===
    "oil": "oil",
    "vegetable oil": "oil",
    "canola oil": "oil",
    "olive oil": "oil",
    "sesame oil": "oil",
    "butter": "oil",
    "margarine": "oil",
    "ghee": "oil",
    "lard": "oil",
    "shortening": "oil",
    "tallow": "oil",
    "fat": "oil",
    "cooking spray": "oil",

    # === LIQUIDS (Water-based, dairy, alcohol, broths) ===
    "water": "liquid",
    "milk": "liquid",
    "cream": "liquid",
    "buttermilk": "liquid",
    "wine": "liquid",
    "beer": "liquid",
    "liquor": "liquid",
    "vodka": "liquid",
    "rum": "liquid",
    "tequila": "liquid",
    "whiskey": "liquid",
    "broth": "liquid",
    "stock": "liquid",
    "juice": "liquid",
    "espresso": "liquid",
    "coffee": "liquid",
    "tea": "liquid",
    "vinegar": "liquid",

    # === MEATS & HIGH PROTEIN (Animals, seafood, soy blocks, eggs) ===
    "steak": "meat",
    "pork": "meat",
    "chicken": "meat",
    "beef": "meat",
    "meat": "meat",
    "fish": "meat",
    "shrimp": "meat",
    "turkey": "meat",
    "lamb": "meat",
    "duck": "meat",
    "veal": "meat",
    "venison": "meat",
    "sausage": "meat",
    "bacon": "meat",
    "prosciutto": "meat",
    "ham": "meat",
    "salmon": "meat",
    "tuna": "meat",
    "cod": "meat",
    "tilapia": "meat",
    "scallop": "meat",
    "crab": "meat",
    "lobster": "meat",
    "oyster": "meat",
    "clam": "meat",
    "mussel": "meat",
    "squid": "meat",
    "octopus": "meat",
    "tofu": "meat",
    "tempeh": "meat",
    "seitan": "meat",
    "egg": "meat", # Placed here for high-protein macro caps

    # === NOODLES (Pasta and Asian noodles) ===
    "noodle": "noodle",
    "pasta": "noodle",
    "spaghetti": "noodle",
    "macaroni": "noodle",
    "penne": "noodle",
    "fettuccine": "noodle",
    "linguine": "noodle",
    "soba": "noodle",
    "udon": "noodle",
    "ramen": "noodle",
    "vermicelli": "noodle",

    # === GRAINS (Whole grains, breads) ===
    "grain": "grain",
    "rice": "grain",
    "oat": "grain",
    "oatmeal": "grain",
    "quinoa": "grain",
    "barley": "grain",
    "couscous": "grain",
    "cornmeal": "grain",
    "bread": "grain",
    "bun": "grain",
    "roll": "grain",
    "pita": "grain",
    "bagel": "grain",
    "croissant": "grain",

    # === WRAPPERS (Thin enclosing carbs/seaweed) ===
    "wrapper": "wrapper",
    "rice paper": "wrapper",
    "tortilla": "wrapper",
    "wonton": "wrapper",
    "seaweed": "wrapper",
    "nori": "wrapper",
    "phyllo": "wrapper",
    "pastry": "wrapper",
    "crust": "wrapper",

    # === SPICES & SEEDS (Dry flavorings, nuts, extracts) ===
    "spice": "spice",
    "pepper": "spice",
    "peppercorn": "spice",
    "cinnamon": "spice",
    "nutmeg": "spice",
    "cumin": "spice",
    "paprika": "spice",
    "cayenne": "spice",
    "oregano": "spice", # Assumes dry by default
    "vanilla extract": "spice",
    "extract": "spice",
    "nut": "spice",
    "seed": "spice",
    "almond": "spice",
    "walnut": "spice",
    "peanut": "spice",
    "pecan": "spice",
    "cashew": "spice",
    "sesame": "spice",
    "chia": "spice",
    "flax": "spice",
    "chili flake": "spice",
    "pepper flake": "spice",
    "monosodium glutamate": "spice",

    # === FRESH HERBS (Leafy green garnishes) ===
    "herb": "herb",
    "cilantro": "herb",
    "basil": "herb",
    "parsley": "herb",
    "mint": "herb",
    "thyme": "herb",
    "rosemary": "herb",
    "chive": "herb",
    "scallion": "herb",
    "dill": "herb",
    "lemongrass": "herb",

    # === SAUCES & CONDIMENTS (Thick liquids, pastes, spreads) ===
    "sauce": "sauce_condiment",
    "soy sauce": "sauce_condiment",
    "honey": "sauce_condiment",
    "syrup": "sauce_condiment",
    "ketchup": "sauce_condiment",
    "mustard": "sauce_condiment",
    "mayonnaise": "sauce_condiment",
    "mayo": "sauce_condiment",
    "sriracha": "sauce_condiment",
    "hot sauce": "sauce_condiment",
    "hoisin": "sauce_condiment",
    "oyster sauce": "sauce_condiment",
    "peanut butter": "sauce_condiment",
    "almond butter": "sauce_condiment",
    "jam": "sauce_condiment",
    "jelly": "sauce_condiment",
    "paste": "sauce_condiment",
    "tahini": "sauce_condiment",
    "salsa": "sauce_condiment",
    "dip": "sauce_condiment",
    "fish sauce": "sauce_condiment",
    "cheese": "sauce_condiment", # Handled best by volume constraints of condiments

    # === PRODUCE: SMALL (Garlic, berries, olives) ===
    "garlic": "produce_small",
    "clove": "produce_small",
    "shallot": "produce_small",
    "berry": "produce_small",
    "strawberry": "produce_small",
    "blueberry": "produce_small",
    "raspberry": "produce_small",
    "blackberry": "produce_small",
    "grape": "produce_small",
    "cherry": "produce_small",
    "olive": "produce_small",
    "caper": "produce_small",
    "pea": "produce_small",

    # === PRODUCE: MEDIUM (Standard fruits & veggies) ===
    "onion": "produce_medium",
    "potato": "produce_medium",
    "tomato": "produce_medium",
    "carrot": "produce_medium",
    "ginger": "produce_medium",
    "apple": "produce_medium",
    "banana": "produce_medium",
    "orange": "produce_medium",
    "lemon": "produce_medium",
    "lime": "produce_medium",
    "avocado": "produce_medium",
    "cucumber": "produce_medium",
    "zucchini": "produce_medium",
    "eggplant": "produce_medium",
    "celery": "produce_medium",
    "broccoli": "produce_medium",
    "mushroom": "produce_medium",
    "lychee": "produce_small",
    "longan": "produce_small",
    "rambutan": "produce_small",
    "kumquat": "produce_small",
    "tamarind": "produce_small",

    # === PRODUCE: LARGE (Heads of leafy greens, melons, squashes) ===
    "cabbage": "produce_large",
    "cauliflower": "produce_large",
    "lettuce": "produce_large",
    "kale": "produce_large",
    "spinach": "produce_large",
    "watermelon": "produce_large",
    "squash": "produce_large",
    "pumpkin": "produce_large",
    "winter melon": "produce_large",
    "jackfruit": "produce_large",
    "durian": "produce_large",
    "papaya": "produce_large",
    "taro": "produce_large",
}

NOISE_WORDS = [
    # Common Filler Words
    r"of", r"and", r"with", r"your", r"favorite", r"very", r"plus", r"amount", r"about",
    
    # Adjectives & Sizes
    r"big", r"small", r"large", r"medium", r"extra", r"additional", r"approx", 
    r"approximately", r"thick", r"thin", r"organic", r"natural", r"pure", 
    r"homemade", r"store-bought", r"store bought", r"original", r"commercial", r"regular",
    
    # Vague Quantities
    r"handfuls?", r"generous", r"plenty", r"couple", r"dash(es)?", r"pinch(es)?", 
    r"splashes", r"dollop", 
    
    # Units (Make sure these are wiped out!)
    r"oz", r"ounce(s)?", r"pkg", r"package(s)?", r"c", r"cup(s)?", r"qt", r"quart(s)?", 
    r"pt", r"pint(s)?", r"lb", r"pound(s)?", r"tbsp", r"tsp", r"teaspoon(s)?", 
    r"tablespoon(s)?", r"g", r"gram(s)?", r"ml", r"liter(s)?", r"head(s)?", 
    r"bunch(es)?", r"can(s)?", r"tin(s)?", r"box(es)?", r"container(s)?", 
    r"jar(s)?", r"bottle(s)?",
    
    # Prep Verbs & States
    r"chopped", r"minced", r"diced", r"sliced", r"shredded", r"crushed", r"ground", 
    r"grated", r"peeled", r"seeded", r"cored", r"softened", r"melted", r"cooked", 
    r"uncooked", r"raw", r"fresh(ly)?", r"dried", r"snipped", r"blanched", r"toasted", 
    r"roasted", r"scrubbed", r"fine", r"charred", r"jarred",
    
    # Adverbs
    r"finely", r"thinly", r"roughly", r"coarsely", r"lightly", r"tightly packed",
    
    # Instructional / Metadata
    r"optional", r"divided", r"to taste", r"for garnish(ing)?", r"for serving", 
    r"for frying", r"at room temperature", r"recipe follows", r"nife", r"knife",
    r"bring to a boil", r"remove from heat", r"set aside", r"pkgs",
    r"fully incorporate", r"deep golden brown", r"until", r"understanding",
    r"remain", r"remain", r"degree f", r"slowly", r"into piece",

    r"calories", r"carbs", r"carbohydrates", r"protein", r"sodium", r"fat", r"cholesterol", r"dietary fiber", r"mg"
]

# Compile them safely using join
NOISE_PATTERN = re.compile(r"\b(" + "|".join(NOISE_WORDS) + r")\b", flags=re.IGNORECASE)

BANNED_ITEMS = {
    # Equipment, Hardware & Tools
    "measuring cup", "measuring cups", "measuring spoons", "wet measuring", "dry measuring",
    "digital scale", "thermometer", "deep fat thermometer", "instant read thermometer", "candy thermometer",
    "saute pan", "frying pan", "bundt pan", "popover pan", "casserole lid", "mixer bowl", "mixing bowls", 
    "shallow ceramic baking", "baking sheets", "stand mixer paddle attachment", "flat beater", "food processor", 
    "processor", "mesh sieve", "tea kettle filled boiling water", "cooling rack", "oven mitt", "cutting board", 
    "plastic cutting board", "wooden spoon", "spoon", "pizza peel", "nutmeg grater", "cheese grater", 
    "pastry blender", "egg separator", "sifter", "blender", "wire grill brush", "double boiler", "electric rice cooker", 
    "rice cooker", "skillet", "skillets", "pan", "pans", "pot", "pots", "kettle", "canning jars", "canning jars with",
    "plastic martini glass", "chilled martini glass", "mixing glass", "wineglass", "wineglasses", "cupcake holders",
    
    # Packaging, Disposables & Trash
    "ziploc", "ziploc bags", "plastic freezer bags", "corks", "straws", "aluminum foil", "foil", "plastic wrap", 
    "wax paper disk", "skewers", "wooden skewers", "metal skewers", "toothpick", "toothpicks", "lollipop sticks",
    "paper lollipop sticks", "ice pop sticks", "paintbrush", "black edible ink pen", "liners", "wrapping paper", 
    "christmas ribbon", "yard ribbon", "yardstick", "satin ribbon", "cellophane cover elastic", "copper wire", 
    "cardboard", "heavy cardboard base", "styrofoam block", "dirt", "bugs", "worms", "flower pot", "size flower pot",
    
    # Smoking & Fire (0 calories, ignore them)
    "lump charcoal", "charcoal", "mesquite charcoal", "wood chips", "mesquite wood chips", "hickory wood chunks",
    
    # Chemicals & Non-Food (DANGER)
    "household ammonia", "powdered borax", "hammer super washing soda", "kerosene oil", "rubbing alcohol", 
    "dishwashing liquid", "lotion", "bath soap", "soap", "castile soap", "lye", "paraffin", "cake paraffin",
    "glycerin", "glycerine", "vegetable glycerine", "bentonite clay", "acid powder", "lid", "casing", "jigger",
    "caffeine",
    
    # Emotions, Concepts & Poetry
    "love", "understanding", "heap understanding", "patience", "sacrifice", "sacrifice for others", "friendliness", 
    "politeness", "good behavior", "kindness", "honesty", "thoughts", "good thoughts", "prayer", "faults", 
    "laughter", "belief in god", "obedience", "attentiveness", "smile", "friendly words", "courtesy", "wit humor", 
    "warm personality", "forgiveness", "praise", "birthday", "joy", "peace", "goodness", "faith in god", "god's love", 
    "prayers", "caring", "helpfulness", "encouragement", "trust", "self control", "self confidence", "savvy", 
    "determination", "optimism", "heart full love", "hands generosity", "honest friendship", "kisses", "surprises", 
    "hugs", "hugs a day", "good deeds", "scolding", "anger",
    
    # People & Weird Chores
    "husband", "wife", "children", "children's", "lawn waiting to be raked", "loads clothes", "hair", "women", "persons", "adult",
    
    # Text, Headers, UI & Metadata
    "genesis", "exodus", "leviticus", "kings", "proverbs", "isaiah", "bible", "ingredients", "ingredients for recipe", 
    "preparation", "nutrition", "nutritional analysis", "nutritional bonus", "carbohydrate servings", "per serving", 
    "yield", "serve", "finish", "save", "decoration", "decorations", "garnishing", "accompaniments", "tips notes", "work", 
    "play together", "instructions", "directions", "step", "first layer", "middle layer", "bottom layer", "top layer", "layers", 
    "cake bottom", "serving size", "servings", "calories", "carbohydrates", "protein", "sodium", "fat", "cholesterol", 
    "dietary fiber", "nutritional info", "information", "grocery list", "share recipe", "save recipe", "print", "coupon", 
    "coupons", "member since", "online", "television", "photograph by", "tools", "techniques", "world", "time", "means", 
    "night before", "thanksgiving morning", "in am", "overnight", "when loaf cools", "after cooking", "before", "next", 
    "also", "only", "could also", "viewer", "center", "centre", "bottom", "place", "somewhere", "through", "together", 
    "separate", "amount", "proportions", "minimum", "rate", "base", "mix", "mixture", "filing", "assembly", "assembling", 
    "garnish", "accompaniment", "toppings", "add ins", "meat & seasonings", "batter", "dough", "crust", "filling", "frosting", 
    "glaze", "sauce", "marinade", "dip", "rub", "dry rub", "wet ingredients", "dry ingredients", "everything else",
    "_____", ";-)", "water", "ice", "ice cubes", "a", "makes", "yields", "servings", "total", "approximately",
    "about", "estimated", "attachment", "varieties including", "a stand mixer fit paddle attachment", "* low my be substitute",

    "& nbsp", "nbsp", "a viewer", "any of the", "of the", 
    "mixer", "food processor", "processor", "sheet pan", 
    "oven", "heat", "simmer", "boil"
}

TOOL_KEYWORDS = ["mixer", "bowl", "pan", "scraper", "oven", "attachment", "skillet", "foil"]

def get_category_bypass(name):
    return BYPASS_MAPPING.get(str(name).lower().strip())

_async_client = None

_reranker_instance = None

def get_async_client():
    global _async_client
    if _async_client is None:
        _async_client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="none")
    return _async_client

def get_reranker():
    global _reranker_instance
    if _reranker_instance is None:
        print(f"Loading FastEmbed Reranker ({RERANKER_MODEL_NAME})...")
        _reranker_instance = TextCrossEncoder(model_name=RERANKER_MODEL_NAME)
    return _reranker_instance

def ensure_directories() -> None:
    os.makedirs(CACHE_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

ensure_directories()