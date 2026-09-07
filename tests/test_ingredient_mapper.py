"""Cascade mapper: LLM phrases, ILIKE top-5, judge id+portion (or reject)."""

from __future__ import annotations

from fastapi import HTTPException

from rag.ingredient_mapper import (
    CatalogIndex,
    CatalogIngredient,
    apply_adaptive_clamps,
    map_ingredient_lines,
    search_catalog_ilike,
)

WING = CatalogIngredient(
    id=172390,
    name="Chicken, broilers or fryers, wing, meat and skin, raw",
    natural_name="raw chicken wings",
    portions=[
        {"unit": "package", "amount": 1.0, "grams": 1150.0},
        {"unit": "oz", "amount": 4.0, "grams": 113.0},
        {"unit": "piece", "amount": 1.0, "grams": 107.0},
    ],
)

RICE = CatalogIngredient(
    id=900001,
    name="Rice, white, long-grain, regular, raw",
    natural_name="white rice",
    portions=[{"unit": "cup", "amount": 1.0, "grams": 185.0}],
)


def _chicken_rows() -> list[CatalogIngredient]:
    rows = [WING]
    for index in range(5):
        rows.append(
            CatalogIngredient(
                id=200 + index,
                name=f"Chicken, broilers or fryers, meat only, variant {index}",
                natural_name="chicken" if index == 0 else f"chicken meat {index}",
                portions=[{"unit": "piece", "amount": 1.0, "grams": 90.0 + index}],
            )
        )
    return rows


def _catalog(rows: list[CatalogIngredient]) -> CatalogIndex:
    by_id = {row.id: row for row in rows}
    by_lower: dict[str, list[CatalogIngredient]] = {}
    for row in rows:
        for label in (row.natural_name.lower(), row.name.lower()):
            by_lower.setdefault(label, []).append(row)
    return CatalogIndex(by_id=by_id, by_lower=by_lower, rows=rows)


def test_ilike_skips_fried_phrase_and_finds_chicken_wing():
    catalog = _catalog(_chicken_rows())
    assert search_catalog_ilike(catalog, "fried chicken wing") == []
    wing_hits = search_catalog_ilike(catalog, "chicken wing")
    assert [row.id for row in wing_hits] == [WING.id]
    chicken_hits = search_catalog_ilike(catalog, "chicken")
    assert len(chicken_hits) == 5
    assert chicken_hits[0].natural_name == "chicken"


COOKED_RICE = CatalogIngredient(
    id=169757,
    name="Rice, white, long-grain, regular, unenriched, cooked without salt",
    natural_name="cooked white rice",
    portions=[{"unit": "cup", "amount": 1.0, "grams": 158.0}],
)
RICE_NOODLES = CatalogIngredient(
    id=168914,
    name="Rice noodles, cooked",
    natural_name="cooked rice noodles",
    portions=[{"unit": "cup", "amount": 1.0, "grams": 176.0}],
)


def test_cooked_rice_outranks_rice_noodles():
    catalog = _catalog([RICE_NOODLES, COOKED_RICE, RICE])
    hits = search_catalog_ilike(catalog, "cooked rice")
    assert hits[0].id == COOKED_RICE.id


def test_map_cooked_rice_uses_cooked_row_not_noodles():
    catalog = _catalog([RICE_NOODLES, COOKED_RICE, RICE])

    def split_fn(_lines):
        return [["cooked rice", "rice"]]

    def judge_fn(jobs):
        ids = [row.id for row in jobs[0]["phrases"][0]["candidates"]]
        assert COOKED_RICE.id in ids
        assert ids[0] == COOKED_RICE.id
        return [(COOKED_RICE.id, "g")]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram cooked rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == COOKED_RICE.id
    assert mapped[0]["total_grams"] == 250.0
    assert mapped[0]["quantity"] == 250.0
    assert mapped[0]["unit"] == "g"


def test_fried_chicken_wing_accepts_piece_portion():
    catalog = _catalog(_chicken_rows())

    def split_fn(lines):
        assert lines == ["1 fried chicken wing"]
        return [["fried chicken wing", "chicken wing", "chicken"]]

    def judge_fn(jobs):
        phrases = [group["phrase"] for group in jobs[0]["phrases"]]
        assert phrases == ["fried chicken wing", "chicken wing", "chicken"]
        assert jobs[0]["phrases"][0]["candidates"] == []
        assert [row.id for row in jobs[0]["phrases"][1]["candidates"]] == [WING.id]
        return [(WING.id, "piece")]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        estimated_servings=1,
    )
    assert ner == ["chicken wing"]
    assert mapped[0]["mapped_id"] == WING.id
    assert mapped[0]["total_grams"] == 107.0
    assert mapped[0]["grams_per_serving"] == 107.0
    assert mapped[0]["quantity"] == 1.0
    assert mapped[0]["unit"] == "piece"


def test_reject_wing_falls_through_to_chicken():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing", "chicken wing", "chicken"]]

    def judge_fn(jobs):
        chicken_ids = {row.id for row in jobs[0]["phrases"][2]["candidates"]}
        assert 200 in chicken_ids
        return [(200, "piece")]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == 200
    assert mapped[0]["total_grams"] == 90.0
    assert ner == ["chicken"]


def test_explicit_grams_ignore_portion_weight():
    catalog = _catalog([RICE])

    def split_fn(_lines):
        return [["rice"]]

    def judge_fn(_jobs):
        return [(RICE.id, "cup")]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == RICE.id
    assert mapped[0]["total_grams"] == 250.0
    assert mapped[0]["quantity"] == 250.0
    assert mapped[0]["unit"] == "g"


def test_judge_reject_raises_when_require_all():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing", "chicken wing", "chicken"]]

    def judge_fn(_jobs):
        return [(None, None)]

    try:
        map_ingredient_lines(
            lines=["1 frying pan"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=judge_fn,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("unmapped line should 400")


def test_judge_exception_falls_back_to_heuristic():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing", "chicken wing", "chicken"]]

    def judge_fn(_jobs):
        raise RuntimeError("structured output failed")

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == WING.id
    assert mapped[0]["total_grams"] == 107.0
    assert ner == ["chicken wing"]


def test_build_recipe_nutrition_scales_per_100g():
    from rag.ingredient_mapper import build_recipe_nutrition

    rice = CatalogIngredient(
        id=900001,
        name="Rice",
        natural_name="white rice",
        nutrition={"Calories (kcal)": 130, "Protein (g)": 2.7},
    )
    catalog = _catalog([rice])
    mapped = [{"mapped_id": 900001, "mapped_name": "Rice", "total_grams": 200}]
    result = build_recipe_nutrition(
        mapped,
        servings=2,
        catalog=catalog,
        display_ingredients=["250 gram rice"],
    )
    assert result is not None
    assert result["total"]["Calories (kcal)"] == 260.0
    assert result["per_serving"]["Calories (kcal)"] == 130.0
    assert result["ingredients"][0]["grams"] == 200.0
    assert result["ingredients"][0]["display_string"] == "250 gram rice"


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
