from rag.components.explanations import recommendation_reason
from rag.components.personalize import personalize_rerank


def _hit(name, score, ner, **extra):
    payload = {
        "RecipeName": name,
        "ner": ner,
        "relevance_score": score,
        "dietary_restrictions": extra.get("diets", []),
    }
    payload.update(extra)
    return payload


def test_behavior_boosts_a_matching_ingredient_above_a_higher_semantic_hit():
    ranked = personalize_rerank(
        [
            _hit("Plain Rice", 1.0, ["rice"]),
            _hit("Chicken Soup", 0.7, ["chicken", "soup"]),
        ],
        preferred_terms=[],
        disliked_ingredients=[],
        behavioral_preferences={"ingredient_weights": {"chicken": 4.0}},
    )
    assert ranked[0]["RecipeName"] == "Chicken Soup"
    assert ranked[0]["personalization"]["matches"][0]["facet"] == "ingredient"
    assert ranked[0]["personalization"]["matches"][0]["value"] == "chicken"


def test_explicit_dislike_still_penalizes():
    ranked = personalize_rerank(
        [
            _hit("Liver Plate", 1.0, ["liver"]),
            _hit("Tofu Bowl", 0.9, ["tofu"]),
        ],
        preferred_terms=[],
        disliked_ingredients=["liver"],
        behavioral_preferences={},
    )
    assert ranked[0]["RecipeName"] == "Tofu Bowl"


def test_reason_uses_real_matches_and_stays_empty_without_them():
    assert recommendation_reason([], "vi") is None
    text = recommendation_reason(
        [
            {"facet": "ingredient", "value": "chicken", "contribution": 0.3},
            {"facet": "nutrition", "value": "high_protein", "contribution": 0.12},
        ],
        "vi",
    )
    assert text == "Bạn thường chọn món có chicken và nhiều protein."
    english = recommendation_reason(
        [{"facet": "favorite_food", "value": "soup", "contribution": 0.15}],
        "en",
    )
    assert english == "Matches a food you like: soup."
