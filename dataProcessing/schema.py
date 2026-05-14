from typing import Literal
from pydantic import BaseModel, Field

class IngredientDensity(BaseModel):
    assigned_category: Literal[
        "grain", "noodle", "liquid", "oil", "spice", "herb", 
        "wrapper", "powder", "produce_small", "produce_medium", "produce_large", 
        "meat", "sauce_condiment"
    ] = Field(
        description="""Classify into the best physical category:
        - grain: rice, oats, quinoa, bread
        - noodle: pasta, ramen, udon, rice noodles
        - liquid: milk, juice, water, wine
        - oil: olive, vegetable, sesame oil
        - spice: salt, pepper, dried herbs, nuts, seeds
        - herb: fresh leafy plants (cilantro, basil)
        - wrapper: tortillas, rice paper, seaweed
        - powder: flour, sugar, starch, cocoa
        - produce_small: garlic cloves, berries, grapes, cherry tomatoes
        - produce_medium: apples, onions, potatoes, standard tomatoes, bell peppers
        - produce_large: whole cabbages, watermelons, pumpkins, squashes
        - meat: beef, chicken, fish, tofu
        - sauce_condiment: mayo, peanut butter, jam, soy sauce
        """
    )
    grams_per_cup: float = Field(description="Weight of 1 standard cup.")
    grams_per_piece: float = Field(description="Weight of 1 whole piece or unit.")
    grams_per_container: float = Field(description="Weight of a standard container/jar.")
    grams_per_can: float = Field(description="Weight of a standard metal can.")
    grams_per_bottle: float = Field(description="Weight of a standard bottle.")
    grams_per_package: float = Field(description="Weight of a standard plastic package.")
    grams_per_box: float = Field(description="Weight of a standard cardboard box.")
    unquantified_default_grams: float = Field(description="Fallback weight if no amount given.")