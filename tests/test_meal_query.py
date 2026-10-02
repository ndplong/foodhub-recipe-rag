from rag.components.constrained_retrieve import gate_hits, retrieval_lanes
from rag.meal_suggest import (
    _build_slot_query,
    _pick_ranked,
    meal_slot_queries,
    preference_query_terms,
)


def test_empty_preferences_do_not_change_the_meal_query():
    assert _build_slot_query("breakfast", "gain weight") == "light breakfast gain weight"


def test_meal_queries_keep_the_meal_first_and_add_one_preference_at_a_time():
    payload = {
        "primary_goal": "gain_weight",
        "favorite_foods": ["chicken", "tuna", "shrimp"],
        "behavioral_preferences": {
            "ingredient_weights": {"fish": 25},
            "nutrition_affinity": {"high_protein": 2},
        },
    }
    base = "light breakfast gain weight high protein"
    assert meal_slot_queries(payload)["breakfast"] == [
        base,
        f"{base} chicken",
        f"{base} tuna",
        f"{base} shrimp",
        f"{base} fish",
        f"{base} chicken tuna shrimp",
    ]


def test_no_preferences_search_only_the_meal():
    assert meal_slot_queries({})["breakfast"] == ["light breakfast"]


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


def test_chat_query_keeps_the_request_and_adds_one_preference_at_a_time():
    foods, nutrition, combine = preference_query_terms(
        {
            "favorite_foods": ["shrimp"],
            "behavioral_preferences": {
                "ingredient_weights": {"fish": 25},
                "nutrition_affinity": {"high_protein": 2},
            },
        }
    )
    assert retrieval_lanes("rice", foods, nutrition, keep_base=True, combine=combine) == [
        "rice",
        "rice shrimp",
        "rice fish",
        "rice high protein",
        "rice shrimp fish",
    ]
    assert retrieval_lanes("fish rice", foods, nutrition, keep_base=True, combine=combine) == [
        "fish rice",
        "fish rice shrimp",
        "fish rice high protein",
    ]


def test_several_favorites_are_also_searched_together():
    assert retrieval_lanes("rice", ["egg", "chicken"], keep_base=True) == [
        "rice",
        "rice egg",
        "rice chicken",
        "rice egg chicken",
    ]


def test_a_request_that_names_no_food_searches_the_favorites_together():
    foods, nutrition, combine = preference_query_terms(
        {
            "favorite_foods": ["egg", "chicken"],
            "behavioral_preferences": {
                "ingredient_weights": {"salt": 0.87, "pepper": 0.72},
                "nutrition_affinity": {"high_protein": 10},
            },
        }
    )
    assert foods[:2] == ["egg", "chicken"]
    assert retrieval_lanes(
        "give me some recipe", foods, nutrition, keep_base=False, combine=combine
    ) == [
        "egg",
        "chicken",
        "salt",
        "pepper",
        "high protein",
        "egg chicken",
    ]


def _hit(name: str, ner: list[str], score: float = 0.0) -> dict:
    return {"RecipeId": name, "RecipeName": name, "ner": ner, "relevance_score": score}


def test_ingredient_query_drops_recipes_that_miss_the_user_term():
    base = [_hit("Plain Bread", ["bread"]), _hit("Shrimp Rice", ["shrimp", "rice"])]
    extra = [_hit("Fish With Rice", ["fish", "rice"]), _hit("Easy Shrimp", ["shrimp"])]
    kept = gate_hits(base, extra, {}, "rice", require_terms=True)
    assert [hit["RecipeName"] for hit in kept] == ["Shrimp Rice", "Fish With Rice"]


def test_dinner_query_keeps_a_close_preference_hit_and_drops_a_far_one():
    base = [_hit("Roast Chicken", ["chicken"], 0.4)]
    extra = [_hit("Shrimp Scampi", ["shrimp"], 0.2), _hit("Breakfast Burrito", ["egg"], 0.05)]
    scores = {
        "Roast Chicken": 0.4,
        "Shrimp Scampi": 0.45,
        "Breakfast Burrito": 0.1,
    }
    kept = gate_hits(base, extra, scores, "satisfying dinner", require_terms=False)
    assert [hit["RecipeName"] for hit in kept] == ["Shrimp Scampi", "Roast Chicken"]


