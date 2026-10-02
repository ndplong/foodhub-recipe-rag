from datetime import date, timedelta

from rag.meal_suggest import (
    _build_slot_query,
    _pick_slot,
    meal_slot_queries,
    merge_search_query,
    preference_query_bits,
    preference_query_terms,
    slot_focus_terms,
)


def test_slot_query_includes_the_strong_preference_terms():
    payload = {
        "primary_goal": "gain_weight",
        "favorite_foods": [],
        "behavioral_preferences": {
            "ingredient_weights": {
                "fish": 25,
                "mayonnaise": 25,
                "butter": 0.25,
                "chives": 0.25,
            },
            "nutrition_affinity": {"high_protein": 2},
        },
    }
    extra = preference_query_bits(payload)
    assert extra == "fish mayonnaise high protein"
    assert _build_slot_query("dinner", f"gain weight {extra}") == (
        "satisfying dinner gain weight fish mayonnaise high protein"
    )


def test_empty_preferences_do_not_change_the_meal_query():
    assert preference_query_bits({"behavioral_preferences": {}}) == ""
    assert _build_slot_query("breakfast", "gain weight") == "light breakfast gain weight"


def _sample_payload(suggestion_date: date) -> dict:
    return {
        "suggestion_date": suggestion_date.isoformat(),
        "primary_goal": "gain_weight",
        "favorite_foods": ["chicken", "meat", "pork", "tuna", "shrimp"],
        "behavioral_preferences": {
            "ingredient_weights": {"fish": 25, "butter": 0.25},
            "nutrition_affinity": {"high_protein": 2},
        },
    }


def test_each_slot_searches_every_seated_food_on_its_own():
    payload = _sample_payload(date(2026, 10, 2))
    queries = meal_slot_queries(payload)
    breakfast = queries["breakfast"]
    prefix = "light breakfast gain weight high protein "
    tails = [query.removeprefix(prefix).strip() for query in breakfast]
    assert sorted(tails) == ["chicken", "fish", "meat", "pork", "shrimp", "tuna"]
    assert all(" " not in tail for tail in tails)


def test_every_meal_searches_the_same_foods_with_its_own_seed():
    payload = _sample_payload(date(2026, 10, 2))
    queries = meal_slot_queries(payload)
    def tails(slot: str, seed: str) -> list[str]:
        return [query.removeprefix(seed).strip() for query in queries[slot]]

    breakfast = tails("breakfast", "light breakfast gain weight high protein")
    lunch = tails("lunch", "balanced lunch gain weight high protein")
    dinner = tails("dinner", "satisfying dinner gain weight high protein")
    assert breakfast == lunch == dinner
    assert breakfast[0] == "chicken"


def test_fewer_foods_than_seats_search_each_food_once():
    payload = {
        "favorite_foods": ["chicken"],
        "behavioral_preferences": {"ingredient_weights": {"fish": 25}},
    }
    assert meal_slot_queries(payload)["dinner"] == [
        "satisfying dinner chicken",
        "satisfying dinner fish",
    ]


def test_no_preferences_search_only_the_meal():
    assert meal_slot_queries({})["breakfast"] == ["light breakfast"]


def _dish(recipe_id: str, title: str) -> dict:
    return {"RecipeId": recipe_id, "RecipeName": title, "ner": []}


def test_picks_the_top_dish_of_each_ingredient():
    lanes = [
        ("chicken", [_dish("c1", "Chicken Stew"), _dish("c2", "Chicken Rice")]),
        ("meat", [_dish("m1", "Meat Loaf")]),
        ("pork", [_dish("p1", "Pork Chop")]),
        ("tuna", []),
        ("shrimp", [_dish("s1", "Shrimp Salad")]),
    ]
    open_hits = [_dish("o1", "Oatmeal"), _dish("c3", "Chicken Omelette")]
    assert _pick_slot(lanes, open_hits, set()) == ["c1", "m1", "p1", "o1", "s1"]


def test_a_used_winner_falls_through_to_the_next_dish_in_that_lane():
    lanes = [("chicken", [_dish("c1", "Chicken Stew"), _dish("c2", "Chicken Rice")])]
    assert _pick_slot(lanes, [], {"c1"}, minimum=1, maximum=1) == ["c2"]


def test_four_ingredient_winners_are_topped_up_to_five():
    lanes = [
        ("chicken", [_dish("c1", "Chicken Stew"), _dish("c2", "Chicken Rice")]),
        ("tuna", [_dish("t1", "Tuna Salad")]),
        ("shrimp", [_dish("s1", "Shrimp Noodles")]),
        ("fish", [_dish("f1", "Baked Fish")]),
    ]
    open_hits = [_dish("o1", "Oatmeal"), _dish("o2", "Yogurt")]
    assert _pick_slot(lanes, open_hits, set()) == ["c1", "t1", "s1", "f1", "o1"]


def test_more_than_ten_foods_keep_the_same_ten_seats_all_day():
    foods = [f"food{index}" for index in range(12)]
    day = date(2026, 10, 2)
    focused = slot_focus_terms({"favorite_foods": foods, "suggestion_date": day.isoformat()})
    assert focused["breakfast"] == focused["lunch"] == focused["dinner"]
    assert len(focused["breakfast"]) == 10
    next_day = slot_focus_terms({"favorite_foods": foods, "suggestion_date": (day + timedelta(days=1)).isoformat()})
    assert next_day["breakfast"] != focused["breakfast"]
    assert next_day["breakfast"][0] == focused["breakfast"][1]
    assert next_day["lunch"] == next_day["dinner"] == next_day["breakfast"]


def test_a_short_list_repeats_a_lane_only_to_reach_five():
    lanes = [("chicken", [_dish(f"c{index}", f"Chicken {index}") for index in range(5)])]
    assert _pick_slot(lanes, [], set()) == ["c0", "c1", "c2", "c3", "c4"]


def test_chat_query_keeps_the_ingredient_on_hand_and_adds_the_strongest_preference():
    terms = preference_query_terms(
        {
            "favorite_foods": [],
            "behavioral_preferences": {
                "ingredient_weights": {"fish": 25, "butter": 0.25},
                "nutrition_affinity": {"high_protein": 2},
            },
        }
    )
    assert merge_search_query("rice", terms) == "rice fish high protein"
    assert merge_search_query("fish rice", terms) == "fish rice high protein"
