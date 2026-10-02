from rag.meal_suggest import (
    _build_slot_query,
    _pick_ranked,
    apply_chat_coverage,
    choose_coverage,
    coverage_hit_ok,
    meal_slot_queries,
    place_coverage,
)


def test_empty_preferences_do_not_change_the_meal_query():
    assert _build_slot_query("breakfast", "gain weight") == "light breakfast gain weight"


def test_meal_queries_follow_the_meal_and_leave_ingredients_for_rerank():
    payload = {
        "primary_goal": "gain_weight",
        "favorite_foods": ["chicken", "tuna", "shrimp"],
        "behavioral_preferences": {
            "ingredient_weights": {"fish": 25},
            "nutrition_affinity": {"high_protein": 2},
        },
    }
    queries = meal_slot_queries(payload)
    assert queries == {
        "breakfast": "light breakfast gain weight high protein",
        "lunch": "balanced lunch gain weight high protein",
        "dinner": "satisfying dinner gain weight high protein",
    }


def test_no_preferences_search_only_the_meal():
    assert meal_slot_queries({})["breakfast"] == "light breakfast"


def _dish(recipe_id: str, title: str) -> dict:
    return {"RecipeId": recipe_id, "RecipeName": title, "ner": []}


def test_rerank_order_is_kept_and_capped_at_ten():
    hits = [_dish(f"r{index}", f"Dish {index}") for index in range(12)]
    assert _pick_ranked(hits, set()) == [f"r{index}" for index in range(10)]


def test_a_short_pool_returns_what_it_has():
    hits = [_dish(f"r{index}", f"Dish {index}") for index in range(3)]
    assert _pick_ranked(hits, set()) == ["r0", "r1", "r2"]


def test_ids_used_by_an_earlier_meal_are_skipped():
    hits = [_dish("a", "A"), _dish("b", "B"), _dish("c", "C")]
    assert _pick_ranked(hits, {"a"}, minimum=1, maximum=2) == ["b", "c"]


def test_a_missing_favorite_goes_to_the_meal_that_matches_it():
    breakfast = {**_dish("s1", "Shrimp Omelette"), "relevance_score": 0.2}
    dinner = {**_dish("s2", "Shrimp Stir Fry"), "relevance_score": 0.8}
    assert choose_coverage({"breakfast": breakfast, "lunch": None, "dinner": dinner})[0] == "dinner"


def test_coverage_fills_a_free_seat_and_otherwise_replaces_the_last_dish():
    assert place_coverage(["a", "b"], "s", 10) == ["a", "b", "s"]
    assert place_coverage(["a", "b", "c"], "s", 3) == ["a", "b", "s"]


def test_chat_coverage_must_match_the_user_request_and_keeps_the_last_seat():
    shrimp_only = _dish("s", "Garlic Shrimp")
    shrimp_rice = _dish("sr", "Shrimp Fried Rice")
    assert coverage_hit_ok(shrimp_only, "shrimp", "rice") is False
    assert coverage_hit_ok(shrimp_rice, "shrimp", "rice") is True
    current = [_dish(f"r{index}", f"Rice Dish {index}") for index in range(5)]
    covered = apply_chat_coverage(current, shrimp_rice)
    assert [item["RecipeId"] for item in covered] == ["r0", "r1", "r2", "r3", "sr"]


