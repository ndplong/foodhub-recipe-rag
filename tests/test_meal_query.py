from rag.meal_suggest import _build_slot_query, merge_search_query, preference_query_bits, preference_query_terms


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
