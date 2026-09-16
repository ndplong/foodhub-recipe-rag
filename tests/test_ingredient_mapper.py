"""Mapper should reproduce TextRAG recipes.csv (NER key + clamps)."""

from __future__ import annotations

import csv
import json

from rag.ingredient_mapper import (
    align_ingredients,
    apply_adaptive_clamps,
    load_catalog_index,
    load_id_map,
    map_ingredient_lines,
    recipe_data_root,
)

RECIPE_7401_LINES = [
    "1 cup chicken stock or 1 cup fish stock",
    "2 cups coconut milk",
    "1 tablespoon fish sauce",
    "1 tablespoon sugar",
    "4 kaffir lime leaves",
    "1 stalk lemongrass",
    "1 small red chile",
    "4 white fish fillets",
    "1 tablespoon lime juice",
]

RECIPE_7401_NER = [
    "chicken",
    "coconut milk",
    "fish sauce",
    "sugar",
    "lime leaves",
    "stalk lemongrass",
    "red chile",
    "white fish",
    "lime juice",
]


def _csv_recipe(recipe_id: str) -> dict:
    path = recipe_data_root() / "recipes.csv"
    csv.field_size_limit(10**7)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("id")) == recipe_id:
                return row
    raise AssertionError(f"recipe {recipe_id} not in recipes.csv")


def test_align_keeps_dataset_ner_for_chicken_stock():
    pairs = align_ingredients(RECIPE_7401_LINES, RECIPE_7401_NER)
    assert [ner for _, ner in pairs] == RECIPE_7401_NER
    assert pairs[0][1] == "chicken"


def test_align_falls_back_to_cleaned_raw_without_ner():
    pairs = align_ingredients(RECIPE_7401_LINES, [])
    assert pairs[0][1] == "chicken stock"
    assert pairs[4][1] == "lime leaves"
    assert pairs[7][1] == "white fish"


def test_textrag_category_drop_counts_liquids_as_solid():
    items = [
        {"mapped_id": 1, "mapped_name": "broth", "total_grams": 240, "category": "produce_medium"},
        {"mapped_id": 2, "mapped_name": "milk", "total_grams": 480, "category": "produce_medium"},
        {"mapped_id": 3, "mapped_name": "fish", "total_grams": 80, "category": "produce_medium"},
    ]
    mapped, servings = apply_adaptive_clamps(items)
    assert servings == 2
    assert mapped[0]["total_grams"] == 240.0
    assert mapped[0]["grams_per_serving"] == 120.0


def test_apply_adaptive_clamps_keeps_catalog_aisle():
    items = [
        {
            "mapped_id": 1,
            "mapped_name": "biscuits",
            "total_grams": 100,
            "category": "produce_medium",
            "aisle": "Baked Products",
        }
    ]
    mapped, _servings = apply_adaptive_clamps(items)
    assert mapped[0]["aisle"] == "Baked Products"


def test_ensure_mapped_aisles_fills_from_catalog():
    from rag.ingredient_mapper import CatalogIngredient, CatalogIndex, ensure_mapped_aisles

    catalog = CatalogIndex(
        by_id={
            167512: CatalogIngredient(
                id=167512,
                name="biscuits",
                natural_name="biscuit dough",
                aisle="Baked Products",
            )
        },
        by_lower={},
        rows=[],
    )
    filled = ensure_mapped_aisles(
        [{"mapped_id": 167512, "mapped_name": "biscuits", "total_grams": 10}],
        catalog,
    )
    assert filled[0]["aisle"] == "Baked Products"


def test_build_recipe_nutrition_catalog_macros_only():
    from rag.ingredient_mapper import CatalogIngredient, CatalogIndex, build_recipe_nutrition

    catalog = CatalogIndex(
        by_id={
            1: CatalogIngredient(
                id=1,
                name="flour",
                natural_name="flour",
                nutrition={
                    "Calories (kcal)": 364.0,
                    "Protein (g)": 10.0,
                    "Carbohydrates (g)": 76.0,
                    "Fat (g)": 1.0,
                    "Sodium (mg)": 2.0,
                },
            )
        },
        by_lower={},
        rows=[],
    )
    result = build_recipe_nutrition(
        [{"mapped_id": 1, "total_grams": 100}],
        servings=2,
        catalog=catalog,
        display_ingredients=["1 c flour"],
    )
    assert result == {
        "per_serving": {
            "Calories (kcal)": 182.0,
            "Protein (g)": 5.0,
            "Carbohydrates (g)": 38.0,
            "Fat (g)": 0.5,
        }
    }
    assert "total" not in result
    assert "ingredients" not in result


def test_recipe_7401_matches_csv():
    row = _csv_recipe("7401")
    expected = json.loads(row["mapped_ingredients"])
    catalog = load_catalog_index()
    id_map = load_id_map()
    for key in RECIPE_7401_NER:
        assert key in id_map, f"missing cache entry for {key!r}"

    _lines, ner, mapped, servings = map_ingredient_lines(
        lines=RECIPE_7401_LINES,
        ner=RECIPE_7401_NER,
        catalog=catalog,
    )

    assert ner == RECIPE_7401_NER
    assert servings == int(row["estimated_servings"])
    assert [item["mapped_id"] for item in mapped] == [item["mapped_id"] for item in expected]
    assert [item["mapped_name"] for item in mapped] == [item["mapped_name"] for item in expected]
    assert [item["total_grams"] for item in mapped] == [item["total_grams"] for item in expected]
    assert [item["grams_per_serving"] for item in mapped] == [
        item["grams_per_serving"] for item in expected
    ]
    assert all(item.get("aisle") for item in mapped)
    assert mapped[0]["aisle"] == catalog.by_id[mapped[0]["mapped_id"]].aisle


def test_recipe_7401_without_ner_sends_cache_keys():
    catalog = load_catalog_index()
    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=RECIPE_7401_LINES,
        catalog=catalog,
    )
    assert ner[4] == "lime leaves"
    assert ner[7] == "white fish"
    assert mapped[4]["mapped_id"] == 168155
    assert mapped[7]["mapped_id"] == 173711


def test_smoked_paprika_aligns_to_paprika_cache():
    catalog = load_catalog_index()
    paprika_id = load_id_map()["paprika"]
    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 tablespoon smoked paprika"],
        ner=["smoked paprika"],
        catalog=catalog,
    )
    assert ner[0] == "paprika"
    assert mapped[0]["mapped_id"] == paprika_id


def test_qdrant_miss_skips_fuzzy(monkeypatch):
    from fastapi import HTTPException

    catalog = load_catalog_index()
    assert "roasting pan" not in load_id_map()

    monkeypatch.setattr(
        "rag.ingredient_mapper.lookup_ingredient_ids",
        lambda queries: {},
    )
    monkeypatch.setattr(
        "rag.ingredient_mapper.lookup_ingredient_id",
        lambda query: None,
    )

    try:
        map_ingredient_lines(
            lines=["1 roasting pan"],
            ner=["roasting pan"],
            catalog=catalog,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("roasting pan should not map to a food")


def test_qdrant_frog_legs_is_rejected_for_chicken_wing(monkeypatch):
    catalog = load_catalog_index()
    frog = catalog.by_id[168148]
    assert "frog" in frog.name.lower()
    assert "chicken wing" not in load_id_map()

    monkeypatch.setattr(
        "rag.ingredient_mapper.lookup_ingredient_ids",
        lambda queries: {str(q).lower(): frog.id for q in queries},
    )
    monkeypatch.setattr(
        "rag.ingredient_mapper.lookup_ingredient_id",
        lambda query: frog.id,
    )

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 chicken wing", "250 gram rice"],
        catalog=catalog,
    )
    assert ner[0] == "chicken wing"
    assert mapped[0]["mapped_id"] != frog.id
    assert "wing" in mapped[0]["mapped_name"].lower()
    assert "chicken" in mapped[0]["mapped_name"].lower()
    assert mapped[1]["mapped_id"] == 168875
    assert mapped[1]["total_grams"] == 250.0
