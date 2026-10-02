from rag.meal_suggest import (
    _build_slot_query,
    _pick_ranked,
    meal_slot_queries,
    merge_search_query,
    preference_query_terms,
)


def test_empty_preferences_do_not_change_the_meal_query():
    assert _build_slot_query("breakfast", "gain weight") == "light breakfast gain weight"


def test_meal_queries_keep_the_meal_first_and_add_preferences():
    payload = {
        "primary_goal": "gain_weight",
        "favorite_foods": ["chicken", "tuna", "shrimp"],
        "behavioral_preferences": {
            "ingredient_weights": {"fish": 25},
            "nutrition_affinity": {"high_protein": 2},
        },
    }
    assert meal_slot_queries(payload)["breakfast"] == (
        "light breakfast gain weight high protein fish chicken tuna"
    )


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


def test_chat_query_keeps_the_request_and_adds_preferences():
    terms = preference_query_terms(
        {
            "favorite_foods": ["shrimp"],
            "behavioral_preferences": {
                "ingredient_weights": {"fish": 25},
                "nutrition_affinity": {"high_protein": 2},
            },
        }
    )
    assert merge_search_query("rice", terms) == "rice fish shrimp high protein"
    assert merge_search_query("fish rice", terms) == "fish rice shrimp high protein"


