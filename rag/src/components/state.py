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
    user_language: Optional[str]
    mode: str
    search_query: str
    beverage: Optional[str]
    diet: Optional[str]
    clarifying_question: Optional[str]
    retrieved_recipes: List[dict]
    current_recipe: dict
    current_recipe_ingredients: dict
    total_nutrition: dict

class BaseIntent(BaseModel):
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
        description="If the user asks for a drink, return EXACTLY the string 'Beverage'. Otherwise, you MUST return null."
    )

    diet: Optional[STRICT_DIETS] = Field(
        description="Must be EXACTLY one of: 'Vegan', 'Vegetarian', 'Pescetarian', 'Gluten Free', 'Dairy Free', 'Nut Free', 'Alcoholic', 'Non-Alcoholic'. If not explicitly mentioned, you MUST return null."
    )
    clarifying_question: Optional[str] = Field(
        description="If mode is 'clarify', write a short, friendly Chef-persona question. Otherwise, you MUST return null."
    )
    # is_complete: Literal[True] = Field(
    #     description="You must always set this to true. It must be the final key in your JSON response."
    # )
class StartIntent(BaseIntent):
    mode: Literal["suggest", "modify", "clarify"] = Field(
        description="Return 'suggest' for recipe queries or 'clarify' if the request is vague."
    )
class ActiveRecipeIntent(BaseIntent):
    mode: Literal["suggest", "modify", "clarify"] = Field(
        description="Return 'suggest' for recipe queries, 'modify' to change ingredients,  or 'clarify' if the request is vague."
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
        description="The estimated weight in grams for the new ingredient. Default to 100 if unsure."
    )

class RecipeModifications(BaseModel):
    modifications: List[SingleModification] = Field(
        description="A list of all ingredient modifications requested by the user."
    )

class IngredientSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most logical ingredient for a cooking recipe. Pick raw/whole ingredients over processed ones if applicable."
    )