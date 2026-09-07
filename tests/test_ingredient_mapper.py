"""Cascade mapper: LLM phrases, ILIKE search, tournament judge, USDA portion."""

from __future__ import annotations

from fastapi import HTTPException

from rag.ingredient_mapper import (
    CatalogIndex,
    CatalogIngredient,
    ParsedIngredient,
    apply_adaptive_clamps,
    format_unit_prompt_body,
    heuristic_pick_portion,
    heuristic_unit_lines,
    map_ingredient_lines,
    phrases_by_dropping_tokens,
    search_catalog_ilike,
    tournament_pick_id,
)

WING = CatalogIngredient(
    id=172390,
    name="Chicken, broilers or fryers, wing, meat and skin, raw",
    natural_name="raw chicken wings",
    portions=[
        {"sequence_number": 3, "amount": 1.0, "gram_weight": 1150.0, "modifier": "package"},
        {"sequence_number": 1, "amount": 4.0, "gram_weight": 113.0, "modifier": "oz"},
        {"sequence_number": 2, "amount": 1.0, "gram_weight": 107.0, "modifier": "piece"},
    ],
)

RICE = CatalogIngredient(
    id=900001,
    name="Rice, white, long-grain, regular, raw",
    natural_name="white rice",
    portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 185.0, "modifier": "cup"}],
)


def _chicken_rows() -> list[CatalogIngredient]:
    rows = [WING]
    for index in range(5):
        rows.append(
            CatalogIngredient(
                id=200 + index,
                name=f"Chicken, broilers or fryers, meat only, variant {index}",
                natural_name="chicken" if index == 0 else f"chicken meat {index}",
                portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 90.0 + index, "modifier": "piece"}],
            )
        )
    return rows


def _catalog(rows: list[CatalogIngredient]) -> CatalogIndex:
    by_id = {row.id: row for row in rows}
    return CatalogIndex(by_id=by_id, rows=rows)


def test_phrases_drop_one_trailing_token():
    assert phrases_by_dropping_tokens(
        "fried chicken drumstick with meat, skin and bone"
    ) == [
        "fried chicken drumstick with meat skin and bone",
        "fried chicken drumstick with meat skin and",
        "fried chicken drumstick with meat skin",
        "fried chicken drumstick with meat",
        "fried chicken drumstick with",
        "fried chicken drumstick",
        "fried chicken",
        "fried",
    ]
    assert phrases_by_dropping_tokens("cooked rice") == ["cooked rice", "cooked"]
    assert phrases_by_dropping_tokens("") == []


def test_ilike_skips_fried_phrase_and_finds_chicken_wing():
    catalog = _catalog(_chicken_rows())
    assert search_catalog_ilike(catalog, "fried chicken wing") == []
    wing_hits = search_catalog_ilike(catalog, "chicken wing")
    assert [row.id for row in wing_hits] == [WING.id]
    chicken_hits = search_catalog_ilike(catalog, "chicken")
    assert len(chicken_hits) == 6
    assert any(row.natural_name == "chicken" for row in chicken_hits)


COOKED_RICE = CatalogIngredient(
    id=169757,
    name="Rice, white, long-grain, regular, unenriched, cooked without salt",
    natural_name="cooked white rice",
    portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 158.0, "modifier": "cup"}],
)
RICE_NOODLES = CatalogIngredient(
    id=168914,
    name="Rice noodles, cooked",
    natural_name="cooked rice noodles",
    portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 176.0, "modifier": "cup"}],
)


def test_cooked_rice_is_among_catalog_hits():
    catalog = _catalog([RICE_NOODLES, COOKED_RICE, RICE])
    hits = search_catalog_ilike(catalog, "cooked rice")
    assert COOKED_RICE.id in {row.id for row in hits}


def test_map_cooked_rice_uses_cooked_row_not_noodles():
    catalog = _catalog([RICE_NOODLES, COOKED_RICE, RICE])

    def split_fn(_lines):
        return [["cooked rice", "rice"]]

    def judge_fn(jobs):
        ids = [row.id for row in jobs[0]["phrases"][0]["candidates"]]
        assert COOKED_RICE.id in ids
        return [COOKED_RICE.id]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram cooked rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == COOKED_RICE.id
    assert mapped[0]["total_grams"] == 250.0
    assert mapped[0]["quantity"] == 250.0
    assert mapped[0]["unit"] == "g"


LEG = CatalogIngredient(
    id=172378,
    name="Chicken, broilers or fryers, leg, meat and skin, raw",
    natural_name="raw chicken legs",
    portions=[
        {"sequence_number": 1, "amount": 4.0, "gram_weight": 113.0, "modifier": "oz"},
        {
            "sequence_number": 2,
            "amount": 1.0,
            "gram_weight": 344.0,
            "modifier": "leg, with skin (Sum of drumstick+thigh+back)",
        },
        {"sequence_number": 3, "amount": 1.0, "gram_weight": 111.0, "modifier": "drumstick with skin"},
    ],
)


def test_explicit_250g_chicken_leg_uses_grams_not_portion():
    catalog = _catalog([LEG])

    def split_fn(_lines):
        return [["chicken leg", "chicken"]]

    def judge_fn(_jobs):
        return [LEG.id]

    def unit_fn(_jobs):
        raise AssertionError("explicit grams must skip the unit LLM")

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250g chicken leg"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=unit_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == LEG.id
    assert mapped[0]["quantity"] == 250.0
    assert mapped[0]["unit"] == "g"
    assert mapped[0]["total_grams"] == 250.0


def test_chicken_leg_count_uses_usda_portion():
    catalog = _catalog([LEG])

    def split_fn(_lines):
        return [["chicken leg", "chicken"]]

    def judge_fn(_jobs):
        return [LEG.id]

    def unit_fn(jobs):
        assert jobs[0]["ingredient"].id == LEG.id
        return [2]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["1 chicken leg"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=unit_fn,
        estimated_servings=2,
    )
    assert mapped[0]["quantity"] == 1.0
    assert mapped[0]["unit"] == "leg, with skin (Sum of drumstick+thigh+back)"
    assert mapped[0]["total_grams"] == 344.0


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
        return [WING.id]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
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
        return [200]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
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
        return [RICE.id]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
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
        return [None]

    try:
        map_ingredient_lines(
            lines=["1 frying pan"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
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
        unit_fn=heuristic_unit_lines,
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


def test_unit_prompt_body_shows_implied_grams_for_line_qty():
    skin = CatalogIngredient(
        id=172855,
        name="Chicken, skin (drumsticks and thighs), raw",
        natural_name="chicken skin",
        portions=[
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 453.6, "modifier": "lb"},
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 146.0, "modifier": "drumstick"},
        ],
    )
    body = format_unit_prompt_body(
        [{"line_index": 0, "raw": "1 chicken drumstick", "ingredient": skin}]
    )
    assert "parsed: qty=1.0 unit=none no explicit weight (count or volume)" in body
    assert "modifier='lb' implied_grams=453.6" in body
    assert "modifier='drumstick' implied_grams=146.0" in body


def test_heuristic_count_skips_lb_and_prefers_named_cut():
    parsed = ParsedIngredient("1 chicken drumstick")
    picked = heuristic_pick_portion(
        parsed,
        [
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 453.6, "modifier": "lb"},
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 28.35, "modifier": "oz"},
            {"sequence_number": 3, "amount": 1.0, "gram_weight": 146.0, "modifier": "drumstick with skin"},
        ],
    )
    assert picked is not None
    assert picked["modifier"] == "drumstick with skin"
    assert picked["gram_weight"] == 146.0


def test_heuristic_count_picks_piece_closest_to_typical_grams():
    parsed = ParsedIngredient("1 chicken wing")
    picked = heuristic_pick_portion(
        parsed,
        [
            {"sequence_number": 1, "amount": 4.0, "gram_weight": 113.0, "modifier": "oz"},
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 107.0, "modifier": "piece"},
            {"sequence_number": 3, "amount": 1.0, "gram_weight": 1150.0, "modifier": "package"},
        ],
        typical_grams=100.0,
    )
    assert picked is not None
    assert picked["modifier"] == "piece"
    assert picked["gram_weight"] == 107.0


def _skin_row(index: int) -> CatalogIngredient:
    return CatalogIngredient(
        id=3000 + index,
        name=f"Chicken, skin (drumsticks and thighs), raw {index}",
        natural_name=f"chicken skin {index}",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 28.0, "modifier": "oz"}],
    )


DRUMSTICK_MEAT = CatalogIngredient(
    id=172392,
    name="Chicken, broilers or fryers, drumstick, meat and skin, raw",
    natural_name="chicken drumstick",
    portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 146.0, "modifier": "piece"}],
)


def test_search_keeps_hits_past_the_old_top_five():
    rows = [_skin_row(index) for index in range(12)] + [DRUMSTICK_MEAT]
    catalog = _catalog(rows)
    hits = search_catalog_ilike(catalog, "chicken drumstick")
    assert len(hits) == 13
    assert DRUMSTICK_MEAT.id in {row.id for row in hits}


def test_tournament_final_picks_buried_drumstick():
    skins = [_skin_row(index) for index in range(34)]
    candidates = skins[:10] + [DRUMSTICK_MEAT] + skins[10:]
    assert len(candidates) == 35
    assert candidates[10].id == DRUMSTICK_MEAT.id
    sizes: list[list[int]] = []

    def judge_batch(jobs):
        sizes.append(
            [len(group["candidates"]) for job in jobs for group in job["phrases"]]
        )
        picks = []
        for job in jobs:
            ids = [row.id for row in job["phrases"][0]["candidates"]]
            picks.append(DRUMSTICK_MEAT.id if DRUMSTICK_MEAT.id in ids else ids[0])
        return picks

    picked = tournament_pick_id(
        "1 chicken drumstick",
        "chicken drumstick",
        candidates,
        judge_batch,
    )
    assert picked == DRUMSTICK_MEAT.id
    assert sizes[0] == [10, 10, 10, 5]
    assert sizes[1] == [4]


def test_search_drops_branded_rows_unless_query_names_brand():
    kfc = CatalogIngredient(
        id=170345,
        name="KFC, Fried Chicken, EXTRA CRISPY, Drumstick, meat only, skin and breading removed",
        natural_name="kfc fried chicken drumstick",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 41.0, "modifier": "drumstick"}],
    )
    catalog = _catalog([kfc, DRUMSTICK_MEAT])
    generic_hits = search_catalog_ilike(catalog, "chicken drumstick")
    assert [row.id for row in generic_hits] == [DRUMSTICK_MEAT.id]
    branded_hits = search_catalog_ilike(catalog, "kfc chicken drumstick")
    assert kfc.id in {row.id for row in branded_hits}
