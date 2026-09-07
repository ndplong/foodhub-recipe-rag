"""Cascade mapper: LLM phrases, FDC search + rerank top 10, LLM judge, USDA portion."""

from __future__ import annotations

from fastapi import HTTPException

from rag.ingredient_mapper import (
    CatalogIndex,
    CatalogIngredient,
    ParsedIngredient,
    PhraseSplitLine,
    PhraseSplitResult,
    apply_adaptive_clamps,
    format_unit_prompt_body,
    heuristic_pick_portion,
    heuristic_unit_lines,
    llm_pick_id,
    map_ingredient_lines,
    search_catalog_ilike,
    _assign_split_phrases,
    _phrase_fits_line,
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


def test_search_does_not_require_all_words():
    catalog = _catalog(_chicken_rows())
    fried_hits = search_catalog_ilike(catalog, "fried chicken wing")
    assert WING.id in {row.id for row in fried_hits}
    wing_hits = search_catalog_ilike(catalog, "chicken wing")
    assert wing_hits[0].id == WING.id
    chicken_hits = search_catalog_ilike(catalog, "chicken")
    assert len(chicken_hits) <= 10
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
        assert WING.id in {row.id for row in jobs[0]["phrases"][0]["candidates"]}
        return [WING.id]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=heuristic_unit_lines,
        estimated_servings=1,
    )
    assert ner == ["fried chicken wing"]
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
    assert ner == ["fried chicken wing"]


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


def test_phrase_fits_line_rejects_shifted_food_names():
    assert _phrase_fits_line(["white fish fillets"], "1 small red chile") is False
    assert _phrase_fits_line(["lime juice"], "4 white fish fillets") is False
    assert _phrase_fits_line(["red chile"], "1 small red chile") is True
    assert _phrase_fits_line(["cooked rice", "rice"], "250 gram cooked rice") is True


def test_assign_split_phrases_fills_missing_indexes_in_order():
    result = PhraseSplitResult(
        lines=[
            PhraseSplitLine(line_index=0, phrases=["chicken stock"]),
            PhraseSplitLine(line_index=6, phrases=["white fish fillets"]),
            PhraseSplitLine(line_index=7, phrases=["lime juice"]),
        ]
    )
    lines = [
        "1 cup chicken stock",
        "2 cups coconut milk",
        "1 small red chile",
    ]
    assigned = _assign_split_phrases(result, lines)
    assert assigned[0] == ["chicken stock"]
    assert assigned[1] == ["white fish fillets"]
    assert assigned[2] == ["lime juice"]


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
    assert ner == ["fried chicken wing"]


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


def test_search_reranks_exact_drumstick_into_top_ten():
    rows = [_skin_row(index) for index in range(12)] + [DRUMSTICK_MEAT]
    catalog = _catalog(rows)
    hits = search_catalog_ilike(catalog, "chicken drumstick")
    assert len(hits) <= 10
    assert hits[0].id == DRUMSTICK_MEAT.id


def test_judge_picks_once_from_reranked_top_ten():
    skins = [_skin_row(index) for index in range(9)]
    candidates = skins + [DRUMSTICK_MEAT]
    seen_sizes: list[int] = []

    def judge_batch(jobs):
        assert len(jobs) == 1
        size = len(jobs[0]["phrases"][0]["candidates"])
        seen_sizes.append(size)
        ids = [row.id for row in jobs[0]["phrases"][0]["candidates"]]
        return [DRUMSTICK_MEAT.id if DRUMSTICK_MEAT.id in ids else ids[0]]

    picked = llm_pick_id(
        "1 chicken drumstick",
        "chicken drumstick",
        candidates,
        0,
        judge_batch,
    )
    assert picked == DRUMSTICK_MEAT.id
    assert seen_sizes == [10]


def test_search_ranks_more_matching_tokens_first():
    chili = CatalogIngredient(
        id=11819,
        name="Peppers, chili, red, raw",
        natural_name="red chili peppers",
        portions=[],
    )
    apple = CatalogIngredient(
        id=110900,
        name="Apples, red, raw",
        natural_name="red apples",
        portions=[],
    )
    catalog = _catalog([apple, chili])
    hits = search_catalog_ilike(catalog, "red chili")
    assert [row.id for row in hits] == [chili.id, apple.id]
