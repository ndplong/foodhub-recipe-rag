from pydantic import BaseModel, Field


class RecipeQualityReview(BaseModel):
    needs_review: bool = Field(
        description="True if this recipe should be flagged for human review."
    )
    personal_name_in_title: bool = Field(
        description=(
            "True if the title contains a possessive or personal name "
            "(e.g. Grandma Sue's Pie, John's Chili, Mom's Lasagna)."
        )
    )
    title_content_mismatch: bool = Field(
        description=(
            "True if the dish named in the title clearly does not match "
            "what the ingredients and/or directions describe (wrong dish type). "
            "Judge mainly from ingredients + directions; NER is secondary."
        )
    )
    noisy_or_incoherent_content: bool = Field(
        description=(
            "True if ingredients and/or directions have clear data-quality issues "
            "(OCR junk, gibberish, non-food items, multi-recipe mashups, "
            "directions unrelated to ingredients). Optionally true if NER alone "
            "shows extraction noise not already obvious from ingredients."
        )
    )
    reasons: list[str] = Field(
        description=(
            "At most 2 short explanations (each under 100 characters). "
            "Keep reasons compact; do not pad with whitespace."
        ),
        max_length=2,
    )
