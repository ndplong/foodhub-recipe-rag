from typing import List, Optional, Literal
from pydantic import BaseModel, Field
from langgraph.graph.message import MessagesState

STRICT_DIETS = Literal[
    "Vegan", 
    "Vegetarian", 
    "Pescetarian", 
    "Gluten Free", 
    "Dairy Free", 
    "Nut Free",
    "Alcoholic",
    "Non-Alcoholic"
]

class SystemState(MessagesState):
    mode: str
    search_query: str
    beverage: Optional[str]
    diet: Optional[str]
    clarifying_question: Optional[str]
    retrieved_recipes: List[dict]
    current_recipe: dict
    current_recipe_ingredients: dict
    total_nutrition: dict

class UserIntent(BaseModel):
    # reasoning: str = Field(
    #     description="Explain the step-by-step thought process behind the provided values."
    # )
    mode: Literal["suggest", "modify", "clarify"] = Field(
        description="Return 'suggest' for recipe queries, 'modify' to change ingredients, or 'clarify' if the request is vague."
    )
    search_query: str = Field(
        description="A highly descriptive search query. Include ALL constraints (e.g., 'Vegan Mexican dish under 30 minutes')."
    )
    beverage: Optional[Literal["Beverage"]] = Field(
        description="ONLY use 'Beverage' if the user EXPLICITLY asks for a drink (e.g., juice, smoothie, coffee, tea). Otherwise return null."
    )

    diet: Optional[STRICT_DIETS] = Field(
        description="ONLY include a diet if it is EXPLICITLY stated (e.g., 'Vegan', 'Dairy Free', 'Lactose Free'). Do NOT infer from words like 'healthy' or 'light'. Otherwise return null."
    )
    clarifying_question: Optional[str] = Field(
        description="If mode is 'clarify', write a short, friendly Chef-persona question. Otherwise, return null."
    )

class SingleModification(BaseModel):
    action: Literal["add", "remove", "substitute"] = Field(
        description="Is the user adding, removing, or swapping an ingredient?"
    )
    old_ingredient_name: Optional[str] = Field(
        description="The exact name of the current ingredient to remove or substitute. Null if adding."
    )
    new_ingredient_query: Optional[str] = Field(
        description="A search query for the new ingredient to pull from the database. Null if just removing."
    )
    estimated_grams: int = Field(
        description="The estimated weight in grams for the new ingredient. Default to 100 if unsure.",
        default=100
    )

class RecipeModifications(BaseModel):
    modifications: List[SingleModification] = Field(
        description="A list of all ingredient modifications requested by the user."
    )

class IngredientSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most logical ingredient for a cooking recipe. Pick raw/whole ingredients over processed ones if applicable."
    )