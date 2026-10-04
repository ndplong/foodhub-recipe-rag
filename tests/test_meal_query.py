from rag.components.personalize import keep_requested_foods
from rag.meal_suggest import (
    _build_slot_query,
    _pick_ranked,
    meal_slot_queries,
    merge_search_query,
    preference_query_terms,
)


def test_empty_preferences_do_not_change_the_meal_query():
    assert _build_slot_query("breakfast", "gain weight") == "light breakfast gain weight"


def test_each_meal_is_one_query():
    payload = {
        "primary_goal": "gain_weight",
        "favorite_foods": ["chicken", "tuna", "shrimp"],
        "behavioral_preferences": {
            "ingredient_weights": {"fish": 25},
            "nutrition_affinity": {"high_protein": 2},
        },
    }
    assert meal_slot_queries(payload)["breakfast"] == (
        "light breakfast gain weight high protein chicken tuna shrimp fish"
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


def test_chat_puts_the_request_and_preferences_in_one_query():
    terms = preference_query_terms(
        {
            "favorite_foods": ["shrimp"],
            "behavioral_preferences": {
                "ingredient_weights": {"fish": 25},
                "nutrition_affinity": {"high_protein": 2},
            },
        }
    )
    assert merge_search_query("rice", terms) == "rice shrimp fish high protein"
    assert merge_search_query("fish rice", terms) == "fish rice shrimp high protein"


def test_an_open_request_still_includes_favorite_foods():
    terms = preference_query_terms(
        {
            "favorite_foods": ["egg", "chicken"],
            "behavioral_preferences": {
                "ingredient_weights": {"salt": 0.87, "pepper": 0.72},
                "nutrition_affinity": {"high_protein": 10},
            },
        }
    )
    assert merge_search_query("give me some recipe", terms) == (
        "give me some recipe egg chicken salt pepper high protein"
    )


def _hit(name: str, ner: list[str]) -> dict:
    return {"RecipeId": name, "RecipeName": name, "ner": ner}


def test_rice_request_drops_recipes_that_do_not_contain_rice():
    hits = [
        _hit("Plain Bread", ["bread"]),
        _hit("Shrimp Rice", ["shrimp", "rice"]),
        _hit("Fish With Rice", ["fish", "rice"]),
        _hit("Easy Shrimp", ["shrimp"]),
    ]
    kept = keep_requested_foods(hits, "rice")
    assert [hit["RecipeName"] for hit in kept] == ["Shrimp Rice", "Fish With Rice"]
