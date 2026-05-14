import fractions
import re
import itertools

from nlp_utils import UNIT_NORMALIZATION, NOISE_PATTERN, LEMMA, TOOL_KEYWORDS


def normalize_unit(text):
    text = str(text).lower()
    for pattern, unit in UNIT_NORMALIZATION.items():
        if re.search(pattern, text):
            return unit
    return None


def clean_search_text(raw):
    clean_search = str(raw).lower()
    
    clean_search = re.sub(r"http\S+", "", clean_search)
    clean_search = re.sub(r"www\.\S+", "", clean_search)
    clean_search = re.sub(r"\bnone\b", " ", clean_search)
    clean_search = re.sub(r"\([^)]*\)", " ", clean_search)
    clean_search = re.sub(r"^[a-z ]+?: *", "", clean_search)
    clean_search = re.sub(r"\b\d*\s*ounces?,?\s*(weight|fluid)\b", " ", clean_search)

    clean_search = clean_search.split(',')[0]
    clean_search = re.split(r'\bor\b', clean_search)[0]
    clean_search = re.split(r'\bif\b', clean_search)[0]
    clean_search = re.split(r'\bfor\b', clean_search)[0]
    
    clean_search = re.sub(r"[\d\./-]+", " ", clean_search)
    clean_search = re.sub(r"\bx\b", " ", clean_search) 
    clean_search = clean_search.replace("msg", "monosodium glutamate")
    
    clean_search = NOISE_PATTERN.sub("", clean_search)
    clean_search = re.sub(r"[-\s]+", " ", clean_search).strip()

    if clean_search:
        doc = LEMMA(clean_search)
        clean_search = " ".join([token.lemma_ for token in doc])

    clean_search = clean_search.strip(" (:,;-")
    return clean_search if clean_search.strip() else ""


def parse_qty_local(qty_str):
    if not qty_str:
        return None

    s = str(qty_str).lower().strip()
    match = re.search(r"(?<![a-z])(\d+\s+\d+/\d+|\d+/\d+|\d*\.\d+|\d+)", s)
    if match:
        try:
            return float(sum(fractions.Fraction(part) for part in match.group(1).replace("-", " ").split()))
        except Exception:
            pass

    word_map = {"a": 1, "an": 1, "half": 0.5, "quarter": 0.25, "couple": 2}
    for word, value in word_map.items():
        if re.search(rf"\b{word}\b", s):
            return value

    return None


def get_weight_deterministic(raw):
    match = re.search(r"([\d\s\./-]+)\s*(oz|oz\.|ounce|ounces|lb|lb\.|pound|pounds|g|gram|grams|kg)", str(raw).lower())
    if not match:
        return None

    qty = parse_qty_local(match.group(1))
    if qty is None:
        return None

    unit = match.group(2).replace(".", "")
    unit = unit.rstrip("s")

    unit_map = {
        "oz": 28.35,
        "ounce": 28.35,
        "lb": 453.59,
        "pound": 453.59,
        "kg": 1000,
        "g": 1,
        "gram": 1,
    }

    return qty * unit_map.get(unit, 1)


class ParsedIngredient:
    def __init__(self, raw_text):
        self.raw = str(raw_text)
        self.lower = self.raw.lower()
        
        clean = re.sub(r"http\S+", "", self.lower)
        clean = re.sub(r"www\.\S+", "", clean)
        self.clean_lower = clean
        
        self.grams_explicit = get_weight_deterministic(self.clean_lower)
        self.qty = parse_qty_local(self.clean_lower)
        self.unit = normalize_unit(self.clean_lower)
        
        state_keywords = [
            "cooked", "raw", "fresh", "dried", "dry", "canned", 
            "frozen", "roasted", "baked", "boiled", "smoked", "salted", "unsalted"
        ]
        self.found_states = [state for state in state_keywords if state in self.lower]
        if re.search(r"\b(can|cans|tin|tins)\b", self.lower) and "canned" not in self.found_states:
            self.found_states.append("canned")
            
        self.is_cooked = any(w in self.lower for w in ["cooked", "boiled", "steamed", "leftover", "roasted", "baked"])
        self.is_dry_raw = any(w in self.lower for w in ["dry", "raw", "uncooked", "fresh"])


def inject_state_to_query(ner, parsed: ParsedIngredient):
    base_query = clean_search_text(ner)
    if parsed.found_states:
        return f"{' '.join(parsed.found_states)} {base_query}".strip()
    return base_query


def align_ingredients(raws, ners):
    pairs = []
    garbage_words = {"a", "an", "the", "hi", "no", "yes", "and", "or", "with", "for", "some", "few", "any", "favorite"}

    for raw, ner in itertools.zip_longest(raws, ners, fillvalue=""):
        raw_str = str(raw).lower()
        ner_str = str(ner).strip().lower()
        
        is_garbage = False
        
        if not ner_str or len(ner_str) <= 2:
            is_garbage = True
        elif len(ner_str.split()) > 6:
            is_garbage = True
        elif ner_str in garbage_words:
            is_garbage = True
        elif any(char.isdigit() for char in ner_str):
            is_garbage = True
        elif any(char in ner_str for char in ["$", "=", "+", "@", "#", "(", ")", "\""]):
            is_garbage = True
        elif any(tool in ner_str for tool in TOOL_KEYWORDS):
            is_garbage = True
        elif not any(word in raw_str for word in ner_str.split()):
            is_garbage = True
        elif ner_str.endswith(":"):
            is_garbage = True

        if is_garbage:
            ner_str = clean_search_text(raw)
            
        pairs.append((raw, ner_str))
        
    return pairs