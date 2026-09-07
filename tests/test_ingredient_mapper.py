"""Cascade mapper: LLM phrases, ILIKE search, tournament judge, USDA portion."""

from __future__ import annotations

from fastapi import HTTPException

from rag.ingredient_mapper import (
    CatalogIndex,
    CatalogIngredient,
    apply_adaptive_clamps,
    format_unit_prompt_body,
    map_ingredient_lines,
    normalize_phrases,
    parse_query,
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


def _unit_seq(sequence_number: int):
    def unit_fn(jobs):
        return [sequence_number for _ in jobs]

    return unit_fn


def test_parse_query_drops_join_words():
    assert parse_query("chicken drumstick with meat, skin and bone") == [
        "chicken",
        "drumstick",
        "meat",
        "skin",
        "bone",
    ]


def test_parse_query_drops_parentheticals():
    assert parse_query("butter (softened)") == ["butter"]
    assert parse_query("walnuts (chopped finely)") == ["walnuts"]
    assert parse_query("brown sugar (packed)") == ["brown", "sugar"]


def test_normalize_phrases_strips_parentheticals():
    assert normalize_phrases(["butter (softened)", "butter"]) == ["butter"]
    assert normalize_phrases(["brown sugar (packed)", "brown sugar"]) == [
        "brown sugar"
    ]


def test_search_does_not_require_all_words():
    catalog = _catalog(_chicken_rows())
    fried_hits = search_catalog_ilike(catalog, "fried chicken wing")
    assert fried_hits[0].id == WING.id
    wing_hits = search_catalog_ilike(catalog, "chicken wing")
    assert wing_hits[0].id == WING.id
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


def test_cooked_rice_ranks_plain_cooked_above_noodles():
    catalog = _catalog([RICE_NOODLES, COOKED_RICE, RICE])
    hits = search_catalog_ilike(catalog, "cooked rice")
    assert hits[0].id == COOKED_RICE.id
    assert RICE_NOODLES.id in {row.id for row in hits}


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

    def unit_fn(jobs):
        jobs[0]["quantity"] = 250.0
        jobs[0]["total_grams"] = 250.0
        return [None]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram cooked rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=unit_fn,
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

    def unit_fn(jobs):
        jobs[0]["quantity"] = 250.0
        jobs[0]["total_grams"] = 250.0
        return [None]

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
        assert phrases[0] == "fried chicken wing"
        assert "chicken wing" in phrases
        assert "chicken" in phrases
        assert WING.id in {row.id for row in jobs[0]["phrases"][0]["candidates"]}
        return [WING.id]

    _lines, ner, mapped, _servings = map_ingredient_lines(
        lines=["1 fried chicken wing"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=_unit_seq(2),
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
        unit_fn=_unit_seq(1),
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == 200
    assert mapped[0]["total_grams"] == 90.0
    assert ner == ["chicken"]


def test_unit_total_grams_ignored_when_sequence_chosen():
    catalog = _catalog([RICE])

    def split_fn(_lines):
        return [["rice"]]

    def judge_fn(_jobs):
        return [RICE.id]

    def unit_fn(jobs):
        # Model mistake: fills both portion and total_grams.
        jobs[0]["quantity"] = 0.5
        jobs[0]["total_grams"] = 999.0
        return [1]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["1/2 cup rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=unit_fn,
        estimated_servings=1,
    )
    assert mapped[0]["mapped_id"] == RICE.id
    assert mapped[0]["unit"] == "cup"
    assert mapped[0]["quantity"] == 0.5
    assert mapped[0]["total_grams"] == 92.5


def test_explicit_grams_ignore_portion_weight():
    catalog = _catalog([RICE])

    def split_fn(_lines):
        return [["rice"]]

    def judge_fn(_jobs):
        return [RICE.id]

    def unit_fn(jobs):
        jobs[0]["quantity"] = 250.0
        jobs[0]["total_grams"] = 250.0
        return [None]

    _lines, _ner, mapped, _servings = map_ingredient_lines(
        lines=["250 gram rice"],
        catalog=catalog,
        split_fn=split_fn,
        judge_fn=judge_fn,
        unit_fn=unit_fn,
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
            unit_fn=_unit_seq(2),
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("unmapped line should 400")


def test_judge_exception_raises():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing", "chicken wing", "chicken"]]

    def judge_fn(_jobs):
        raise RuntimeError("structured output failed")

    try:
        map_ingredient_lines(
            lines=["1 fried chicken wing"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=judge_fn,
            unit_fn=_unit_seq(2),
            estimated_servings=1,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("judge failure should 400")


def test_split_exception_raises():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        raise RuntimeError("structured output failed")

    try:
        map_ingredient_lines(
            lines=["1 fried chicken wing"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=lambda _jobs: [WING.id],
            unit_fn=_unit_seq(2),
            estimated_servings=1,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("split failure should 400")


def test_unit_exception_raises():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing"]]

    def judge_fn(_jobs):
        return [WING.id]

    def unit_fn(_jobs):
        raise RuntimeError("structured output failed")

    try:
        map_ingredient_lines(
            lines=["1 fried chicken wing"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=judge_fn,
            unit_fn=unit_fn,
            estimated_servings=1,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("unit failure should 400")


def test_unresolved_portion_raises():
    catalog = _catalog(_chicken_rows())

    def split_fn(_lines):
        return [["fried chicken wing"]]

    def judge_fn(_jobs):
        return [WING.id]

    def unit_fn(_jobs):
        return [None]

    try:
        map_ingredient_lines(
            lines=["1 fried chicken wing"],
            catalog=catalog,
            split_fn=split_fn,
            judge_fn=judge_fn,
            unit_fn=unit_fn,
            estimated_servings=1,
        )
    except HTTPException as exc:
        assert exc.status_code == 400
        return
    raise AssertionError("unresolved grams should 400")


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
    assert "LINE 0: '1 chicken drumstick'" in body
    assert "modifier='lb' grams_per_amount=453.6" in body
    assert "modifier='drumstick' grams_per_amount=146.0" in body
    assert body.index("drumstick") < body.index("modifier='lb'")


def test_unit_prompt_prefers_tsp_alias_for_teaspoons_line():
    spice = CatalogIngredient(
        id=171320,
        name="Spices, cinnamon, ground",
        natural_name="ground cinnamon",
        portions=[
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 7.8, "modifier": "tbsp"},
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 2.6, "modifier": "tsp"},
        ],
    )
    body = format_unit_prompt_body(
        [{"line_index": 0, "raw": "4 teaspoons Cinnamon", "ingredient": spice}]
    )
    assert body.index("modifier='tsp'") < body.index("modifier='tbsp'")


def test_search_ranks_plain_apple_above_long_product_title():
    baby = CatalogIngredient(
        id=173511,
        name="Babyfood, apples, dices, toddler",
        natural_name="apples",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 28.35, "modifier": "oz"}],
    )
    plain = CatalogIngredient(
        id=171688,
        name="Apples, raw, with skin",
        natural_name="raw apples with skin",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 182.0, "modifier": "fruit"}],
    )
    catalog = _catalog([baby, plain])
    hits = search_catalog_ilike(catalog, "apples")
    assert hits[0].id == plain.id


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
    assert hits[0].id == DRUMSTICK_MEAT.id


def test_drumstick_phrase_hits_without_requiring_with_or_bone():
    catalog = _catalog([DRUMSTICK_MEAT])
    hits = search_catalog_ilike(
        catalog, "chicken drumstick with meat, skin and bone"
    )
    assert [row.id for row in hits] == [DRUMSTICK_MEAT.id]


def test_search_keeps_both_raw_and_bbq_drumstick_hits():
    bbq = CatalogIngredient(
        id=171126,
        name="Chicken, broiler, rotisserie, BBQ, drumstick, meat and skin",
        natural_name="bbq chicken drumsticks",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 95.0, "modifier": "drumstick"}],
    )
    raw = CatalogIngredient(
        id=172373,
        name="Chicken, broilers or fryers, drumstick, meat and skin, raw",
        natural_name="raw chicken drumsticks",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 146.0, "modifier": "piece"}],
    )
    catalog = _catalog([bbq, raw])
    hits = search_catalog_ilike(catalog, "chicken drumstick with meat, skin and bone")
    assert {row.id for row in hits} == {raw.id, bbq.id}


def test_search_ranks_drumstick_above_skin_and_meat_only():
    skin = _skin_row(0)
    meat_only = CatalogIngredient(
        id=1,
        name="Chicken, meat only, raw",
        natural_name="chicken meat",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 90.0, "modifier": "piece"}],
    )
    catalog = _catalog([skin, meat_only, DRUMSTICK_MEAT])
    hits = search_catalog_ilike(
        catalog, "chicken drumstick with meat, skin and bone"
    )
    assert hits[0].id == DRUMSTICK_MEAT.id
    assert [row.id for row in hits] == [DRUMSTICK_MEAT.id, skin.id, meat_only.id]


def test_drumstick_phrase_hits_without_requiring_with_or_bone():
    catalog = _catalog([DRUMSTICK_MEAT])
    hits = search_catalog_ilike(
        catalog, "chicken drumstick with meat, skin and bone"
    )
    assert [row.id for row in hits] == [DRUMSTICK_MEAT.id]


def test_tournament_final_picks_buried_drumstick():
    skins = [_skin_row(index) for index in range(24)]
    candidates = skins[:7] + [DRUMSTICK_MEAT] + skins[7:]
    assert len(candidates) == 25
    assert candidates[7].id == DRUMSTICK_MEAT.id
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
    assert sizes[:5] == [[5], [5], [5], [5], [5]]
    assert sizes[5:] == [[5]]


def test_align_phrase_splits_recovers_shifted_line_indices():
    from rag.ingredient_mapper import PhraseSplitLine, align_phrase_splits

    lines = [
        "1 small red chile",
        "4 white fish fillets",
        "1 tablespoon lime juice",
    ]
    # LLM copied later lines onto earlier indices (live failure mode).
    shifted = [
        PhraseSplitLine(
            line_index=0, phrases=["white fish fillets", "fish fillets"]
        ),
        PhraseSplitLine(line_index=1, phrases=["lime juice"]),
        PhraseSplitLine(line_index=2, phrases=[]),
    ]
    aligned = align_phrase_splits(lines, shifted)
    assert "chile" in " ".join(aligned[0])
    assert "fish" in " ".join(aligned[1])
    assert aligned[2] == ["lime juice"]


def test_search_decompound_lemongrass_to_lemon_grass():
    grass = CatalogIngredient(
        id=168573,
        name="Lemon grass (citronella), raw",
        natural_name="raw lemon grass",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 4.0, "modifier": "tbsp"}],
    )
    soup = CatalogIngredient(
        id=171184,
        name="SMART SOUP, Vietnamese Carrot Lemongrass",
        natural_name="vietnamese carrot lemongrass soup",
        portions=[{"sequence_number": 1, "amount": 10.0, "gram_weight": 283.0, "modifier": "oz"}],
    )
    catalog = _catalog([soup, grass])
    hits = search_catalog_ilike(catalog, "lemongrass")
    assert hits[0].id == grass.id


def test_search_keeps_closed_allspice_not_all_spice():
    spice = CatalogIngredient(
        id=171315,
        name="Spices, allspice, ground",
        natural_name="ground allspice",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 1.9, "modifier": "tsp"}],
    )
    other = CatalogIngredient(
        id=1,
        name="Spices, mixed",
        natural_name="mixed spice",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 1.0, "modifier": "tsp"}],
    )
    catalog = _catalog([spice, other])
    hits = search_catalog_ilike(catalog, "allspice")
    assert hits[0].id == spice.id


def test_search_multi_token_unknown_word_returns_empty_when_no_pair_cover():
    lime = CatalogIngredient(
        id=168155,
        name="Limes, raw",
        natural_name="raw limes",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 67.0, "modifier": "fruit"}],
    )
    leaf = CatalogIngredient(
        id=168575,
        name="Grape leaves, raw",
        natural_name="raw grape leaves",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 14.0, "modifier": "leaf"}],
    )
    catalog = _catalog([lime, leaf])
    assert search_catalog_ilike(catalog, "kaffir lime leaves") == []


def test_search_left_strips_modifiers_for_chile():
    chile = CatalogIngredient(
        id=168570,
        name="Peppers, hot chile, sun-dried",
        natural_name="sun-dried chiles",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 2.0, "modifier": "pepper"}],
    )
    cabbage = CatalogIngredient(
        id=169977,
        name="Cabbage, red, raw",
        natural_name="raw red cabbage",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 89.0, "modifier": "cup"}],
    )
    # Ensure size adjective is indexed so it is left-stripped, not treated as unknown.
    small = CatalogIngredient(
        id=1,
        name="Small artichokes, canned",
        natural_name="small artichokes",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 30.0, "modifier": "heart"}],
    )
    catalog = _catalog([cabbage, chile, small])
    hits = search_catalog_ilike(catalog, "small red chile")
    assert chile.id in {row.id for row in hits}
    assert hits[0].id == chile.id


def test_parse_query_drops_cup_abbreviation_and_containers():
    assert parse_query("1/2 c. cider vinegar") == ["cider", "vinegar"]
    assert parse_query("1/4 c. sugar") == ["sugar"]
    assert parse_query("1 can sliced beets (reserve juice)") == ["sliced", "beets"]
    assert parse_query("1/2 c. beet juice") == ["beet", "juice"]


def test_search_two_token_compound_does_not_collapse_to_hypernym():
    juice = CatalogIngredient(
        id=171947,
        name="Beverages, fruit juice drink",
        natural_name="fruit juice",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 240.0, "modifier": "cup"}],
    )
    beet = CatalogIngredient(
        id=169145,
        name="Beets, raw",
        natural_name="raw beets",
        portions=[{"sequence_number": 1, "amount": 1.0, "gram_weight": 82.0, "modifier": "beet"}],
    )
    catalog = _catalog([juice, beet])
    assert search_catalog_ilike(catalog, "beet juice") == []


def test_expand_nested_phrases_keeps_two_token_compounds():
    from rag.ingredient_mapper import expand_nested_phrases

    assert expand_nested_phrases(["beet juice", "beet"], "1/2 c. beet juice") == [
        "beet juice"
    ]
    assert "c sugar" not in expand_nested_phrases(["sugar"], "1/4 c. sugar")
    assert expand_nested_phrases(["sugar"], "1/4 c. sugar") == ["sugar"]
    assert expand_nested_phrases(["sliced beets", "beets"]) == [
        "sliced beets",
        "beets",
    ]


def test_expand_nested_phrases_peels_prefixes():
    from rag.ingredient_mapper import expand_nested_phrases

    assert expand_nested_phrases(["small red chile"]) == [
        "small red chile",
        "red chile",
        "chile",
    ]


def test_repair_unit_scales_tablespoon_to_tsp_portion():
    from rag.ingredient_mapper import repair_unit_choice

    sugar = CatalogIngredient(
        id=169655,
        name="Sugars, granulated",
        natural_name="granulated sugar",
        portions=[
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 2.8, "modifier": "serving packet"},
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 4.2, "modifier": "tsp"},
            {"sequence_number": 3, "amount": 1.0, "gram_weight": 200.0, "modifier": "cup"},
        ],
    )
    seq, qty = repair_unit_choice("1 tablespoon sugar", sugar, 3, 1.0)
    assert seq == 2
    assert qty == 3.0


def test_parse_written_quantity_fractions():
    from rag.ingredient_mapper import parse_written_quantity

    assert parse_written_quantity("1/8 cup Walnuts") == 0.125
    assert parse_written_quantity("1/2 cup Water") == 0.5
    assert parse_written_quantity("2 Apples") == 2.0
    assert parse_written_quantity("1 1/2 cup milk") == 1.5


def test_normalize_unit_pick_walnut_fraction_and_chopped_cup():
    from rag.ingredient_mapper import normalize_unit_pick

    walnuts = CatalogIngredient(
        id=170187,
        name="Nuts, walnuts, english",
        natural_name="walnuts",
        portions=[
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 117.0, "modifier": "cup, chopped"},
            {"sequence_number": 2, "amount": 1.0, "gram_weight": 80.0, "modifier": "cup, ground"},
        ],
    )
    seq, qty, grams = normalize_unit_pick(
        "1/8 cup Walnuts (chopped finely)", walnuts, 2, 1.0, None
    )
    assert grams is None
    assert seq == 1
    assert qty == 0.125


def test_normalize_unit_pick_cup_to_floz_for_water():
    from rag.ingredient_mapper import normalize_unit_pick

    water = CatalogIngredient(
        id=173657,
        name="Water, bottled, non-carbonated, NAYA",
        natural_name="bottled water",
        portions=[
            {"sequence_number": 1, "amount": 1.0, "gram_weight": 29.6, "modifier": "fl oz"},
        ],
    )
    seq, qty, grams = normalize_unit_pick("1/2 cup Water", water, -1, 0.5, 29.6)
    assert grams is None
    assert seq == 1
    assert qty == 4.0  # 0.5 cup = 4 fl oz


def test_tournament_single_candidate_still_calls_judge():
    calls = []

    def judge_batch(jobs):
        calls.append(jobs)
        return [None]  # reject the lone soup hit

    soup = CatalogIngredient(
        id=171184,
        name="SMART SOUP, Vietnamese Carrot Lemongrass",
        natural_name="vietnamese carrot lemongrass soup",
        portions=[{"sequence_number": 1, "amount": 10.0, "gram_weight": 283.0, "modifier": "oz"}],
    )
    picked = tournament_pick_id("1 stalk lemongrass", "lemongrass", [soup], judge_batch)
    assert picked is None
    assert len(calls) == 1
