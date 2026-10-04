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
            _hit("Chicken Soup", 0.85, ["chicken", "soup"]),
        ],
        preferred_terms=[],
        disliked_ingredients=[],
        behavioral_preferences={"ingredient_weights": {"chicken": 4.0}},
    )
    assert ranked[0]["RecipeName"] == "Chicken Soup"
    assert ranked[0]["personalization"]["matches"][0]["facet"] == "ingredient"
    assert ranked[0]["personalization"]["matches"][0]["value"] == "chicken"


def test_a_large_relevance_gap_beats_a_full_ingredient_match():
    ranked = personalize_rerank(
        [
            _hit("Plain Rice", 1.0, ["rice"]),
            _hit("Chicken Soup", 0.60, ["chicken", "soup"]),
        ],
        preferred_terms=[],
        disliked_ingredients=[],
        behavioral_preferences={"ingredient_weights": {"chicken": 4.0}},
    )
    assert ranked[0]["RecipeName"] == "Plain Rice"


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


def test_profile_coverage_prefers_the_stronger_diet_and_records_the_move():
    ranked = personalize_rerank(
        [
            _hit("Gluten Salad", 1.0, ["lettuce"], diets=["Gluten Free"], calories_kcal=300),
            _hit("Nut Chicken", 1.0, ["chicken"], diets=["Nut Free"], protein_g=30),
        ],
        preferred_terms=[],
        disliked_ingredients=[],
        behavioral_preferences={
            "diet_affinity": {"Nut Free": 25, "Gluten Free": 6},
            "nutrition_affinity": {"high_protein": 20, "low_calorie": 1},
        },
    )
    assert [item["RecipeName"] for item in ranked] == ["Nut Chicken", "Gluten Salad"]
    winner = ranked[0]["score_breakdown"]
    assert winner["retrieval_rank"] == 2
    assert winner["rerank_rank"] == 1
    assert winner["rank_delta"] == 1
    assert winner["diet"] > ranked[1]["score_breakdown"]["diet"]
    assert winner["nutrition"] > ranked[1]["score_breakdown"]["nutrition"]


def test_empty_profile_keeps_retrieval_order():
    ranked = personalize_rerank(
        [
            _hit("Second", 0.9, ["b"]),
            _hit("First", 0.4, ["a"]),
        ],
        preferred_terms=[],
        disliked_ingredients=[],
        behavioral_preferences={},
    )
    assert [item["RecipeName"] for item in ranked] == ["Second", "First"]
    assert all(item["score_breakdown"]["behavior"] == 0 for item in ranked)
    assert all(item["score_breakdown"]["rank_delta"] == 0 for item in ranked)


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
