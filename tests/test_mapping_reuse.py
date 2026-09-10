"""Exact ingredient-list reuse from recipes.csv (user upsert shortcut)."""

from __future__ import annotations

import ast
import json

from rag.ingredient_mapper import recipe_data_root
from rag.mapping_reuse import find_reused_mapping, normalize_ingredient_lines


def _csv_recipe(recipe_id: str) -> dict:
    import csv

    csv.field_size_limit(10**7)
    path = recipe_data_root() / "recipes.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("id")) == recipe_id:
                return row
    raise AssertionError(f"recipe {recipe_id} not in recipes.csv")


def _recipe_lines(row: dict) -> list[str]:
    raw = row.get("ingredients") or "[]"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(raw)
    return [str(item) for item in parsed]


def test_normalize_drops_blank_lines():
    assert normalize_ingredient_lines([" 1 cup rice ", "", "  "]) == ("1 cup rice",)


def test_csv_reuse_matches_recipe_7401():
    row = _csv_recipe("7401")
    lines = _recipe_lines(row)
    expected = json.loads(row["mapped_ingredients"])

    hit = find_reused_mapping(lines)
    assert hit is not None
    assert hit["source"] == "recipes.csv"
    assert [item["mapped_id"] for item in hit["mapped_ingredients"]] == [
        item["mapped_id"] for item in expected
    ]


def test_csv_reuse_miss_does_not_match_partial():
    assert find_reused_mapping(["1 cup rice that is not a full recipe"]) is None
