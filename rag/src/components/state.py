from typing import List, Optional, Literal, Dict, Any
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
    user_profile: Dict[str, Any]
    mode: str # 'suggest', 'modify', 'clarify', 'discuss'
    search_query: str
    beverage: Optional[str]
    diet: Optional[str]
    target_calories: Optional[int]
    target_protein: Optional[int]
    target_carbs: Optional[int]
    clarifying_question: Optional[str]
    retrieved_recipes: List[dict]
    current_recipe: dict
    current_recipe_ingredients: List[dict]
    total_nutrition: dict

class StartIntent(BaseModel):
    """Schema for when NO recipe is loaded."""
    mode: Literal["suggest", "clarify", "discuss"] = Field(
        description="Route to 'suggest' for new recipes, 'discuss' for general food/cooking chat, or 'clarify' if vague."
    )
    clarifying_question: Optional[str] = Field(
        description="If mode is 'clarify', write a short, friendly Chef-persona question. Otherwise, null."
    )

class ActiveRecipeIntent(BaseModel):
    """Schema for when an Active Recipe IS loaded."""
    mode: Literal["suggest", "modify", "clarify", "discuss"] = Field(
        description="Route to 'suggest' for new recipes, 'modify' to change ingredients, 'discuss' for general food chat, or 'clarify' if vague."
    )
    clarifying_question: Optional[str] = Field(
        description="If mode is 'clarify', write a short, friendly Chef-persona question. Otherwise, null."
    )

class RecipeConstraints(BaseModel):
    search_query: str = Field(
        description="The core food entity. IF a named dish: extract the exact dish name. IF an ingredient list: extract the EXACT comma-separated list of ingredients. Do NOT summarize into generic terms."
    )
    search_type: Literal["title", "ingredients"] = Field(
        description=(
            "Output 'title' if the user asks for a specific, named recipe (e.g., 'Beef Stew', 'Santa Fe Salad'). "
            "Output 'ingredients' ONLY if the user provides a list of loose items they want to cook WITH (e.g., 'shrimp, garlic, and butter', 'what can I make with chicken and rice?'). "
        )
    )
    beverage: Optional[Literal["Beverage"]] = Field(
        default=None,
        description=(
            "Return 'Beverage' ONLY for explicit liquid drinks such as juice, tea, coffee, cocktails, shakes, smoothies. "
            "Return null for ice cream, gelato, sorbet, frozen yogurt, desserts, cakes, or other food."
        )
    )
    diet: Optional[STRICT_DIETS] = Field(
        default=None,
        description="Must be EXACTLY one of the allowed strict diets if explicitly demanded by the user. NO INFERENCE. Otherwise, null."
    )
    target_calories: Optional[int] = Field(
        default=None, 
        description="Target maximum calories if requested. Otherwise null."
    )
    target_protein: Optional[int] = Field(
        default=None, 
        description="Target minimum protein in grams if requested. Otherwise null."
    )
    target_carbs: Optional[int] = Field(
        default=None, 
        description="Target maximum carbs in grams if requested. Otherwise null."
    )

class RecipeSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most appropriate recipe from the retrieved list."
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
    search_strategy: Literal["exact_keyword", "semantic_substitute"] = Field(
        description="Use 'exact_keyword' for specific items (e.g., 'Chicken Breast'). Use 'semantic_substitute' for conceptual swaps (e.g., 'vegan butter alternative')."
    )
    estimated_grams: int = Field(
        description="The estimated weight in grams for the new ingredient. Default to 100 if unsure."
    )

class RecipeModifications(BaseModel):
    modifications: List[SingleModification] = Field(
        description="A list of all ingredient modifications requested by the user or required to hit macro targets."
    )

class IngredientSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most logical ingredient for a cooking recipe. Pick raw/whole ingredients over processed ones if applicable."
    )