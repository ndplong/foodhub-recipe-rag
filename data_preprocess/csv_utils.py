import ast
import json
from typing import Any

import pandas as pd


def clean_list_string(val):
    """Converts \"['a', 'b']\" into a clean string \"a, b\"."""
    if isinstance(val, str) and val.startswith("[") and val.endswith("]"):
        try:
            actual_list = ast.literal_eval(val)
            return ", ".join([str(item) for item in actual_list])
        except (ValueError, SyntaxError):
            return val
    return val


def parse_list_column(val: Any) -> list:
    if not val or val == "[]":
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except (ValueError, SyntaxError):
            return []
    return []


def format_list_for_llm(val: Any, max_chars: int) -> str:
    text = clean_list_string(val) if val else ""
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def load_recipes_csv(path) -> pd.DataFrame:
    return pd.read_csv(path).fillna("")


def review_row_to_dict(row: dict, review: dict) -> dict:
    return {
        "id": row["id"],
        "title": row["title"],
        "ingredients": row["ingredients"],
        "directions": row["directions"],
        "ner": row["ner"],
        "flag_personal_name": review["personal_name_in_title"],
        "flag_title_mismatch": review["title_content_mismatch"],
        "flag_noisy_ingredients": review["noisy_or_incoherent_content"],
        "llm_reasons": json.dumps(review["reasons"], ensure_ascii=False),
        "decision": "remove",
    }
