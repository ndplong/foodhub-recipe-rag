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
    "Non-Alcoholic",
]

PhaseLiteral = Literal["gather", "suggest_candidates", "await_selection", "modify"]

TurnActionLiteral = Literal[
    "gather_more",
    "run_basic_rag",
    "select_recipe",
    "modify",
    "discuss",
    "new_search",
]


class SystemState(MessagesState):
    user_language: Optional[str]
    user_profile: Dict[str, Any]
    phase: Optional[str]
    mode: str  # legacy compat: suggest | modify | clarify | discuss | candidates | detail
    search_query: str
    search_type: Optional[str]
    beverage: Optional[str]
    diet: Optional[str]
    excluded_ingredients: List[str]
    target_calories: Optional[int]
    target_protein: Optional[int]
    target_carbs: Optional[int]
    target_servings: Optional[int]
    clarifying_question: Optional[str]
    retrieved_recipes: List[dict]
    candidate_recipes: List[dict]
    current_recipe: dict
    current_recipe_ingredients: List[dict]
    total_nutrition: dict
    applied_modifications: Optional[List[str]]
    removed_raw_phrases: Optional[List[str]]
    failed_searches: Optional[List[str]]
    validation_passed: Optional[bool]
    validation_feedback: Optional[str]
    suspected_violators: Optional[str]
    modification_plan: Optional[str]
    past_suggestions: List[str]
    substitution_map: Optional[Dict[str, Any]]
    ready_for_rag: Optional[bool]
    pending_criteria_notes: Optional[str]
    turn_action: Optional[str]
    selected_name_or_index: Optional[str]


class TurnDecision(BaseModel):
    """Companion turn classifier — decides the next phase action."""

    reasoning: str = Field(
        description="Briefly explain the user's intent and why this action fits the current phase."
    )
    action: TurnActionLiteral = Field(
        description=(
            "gather_more: still collecting info before search. "
            "run_basic_rag: enough info to search for recipe candidates. "
            "select_recipe: user picks a candidate by name or ordinal. "
            "modify: change the bound (or explicitly named) recipe. "
            "discuss: general food chat, no search/modify. "
            "new_search: abandon current shortlist / start a different search."
        )
    )
    ready_for_rag: bool = Field(
        description=(
            "True when the conversation has enough culinary signal to run basic recipe retrieval "
            "(named dish and/or ingredients and/or clear meal intent). You decide — no hard checklist."
        )
    )
    selected_name_or_index: Optional[str] = Field(
        default=None,
        description=(
            "When the user picks a dish: the recipe name they said, or a 1-based index as a string "
            "(e.g. '1', '2'). Null if not selecting."
        ),
    )
    clarifying_question: Optional[str] = Field(
        default=None,
        description="If gather_more or selection is ambiguous, a short friendly question. Else null.",
    )


class StartIntent(BaseModel):
    """Legacy schema kept for compatibility."""

    reasoning: str = Field(
        description="Briefly explain the user's core intent and why a specific mode is the best fit."
    )
    mode: Literal["suggest", "clarify", "discuss"] = Field(
        description="Route to 'suggest' for new recipes, 'discuss' for general food/cooking chat, or 'clarify' if vague."
    )
    clarifying_question: Optional[str] = Field(
        description="If mode is 'clarify', write a short, friendly Chef-persona question. Otherwise, null."
    )


class ActiveRecipeIntent(BaseModel):
    """Legacy schema kept for compatibility."""

    reasoning: str = Field(
        description="Briefly explain the user's core intent and why a specific mode is the best fit."
    )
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
        ),
    )
    diet: Optional[STRICT_DIETS] = Field(
        default=None,
        description="Must be EXACTLY one of the allowed strict diets if explicitly demanded by the user. NO INFERENCE. Otherwise, null.",
    )
    excluded_ingredients: List[str] = Field(
        default_factory=list,
        description=(
            "Ingredients the user explicitly wants excluded. "
            "CRITICAL: You MUST include the exact ingredient AND its common culinary synonyms. "
            "For example, if the user says 'no green onions', output ['green onion', 'scallions', 'spring onions']."
        ),
    )
    target_calories: Optional[int] = Field(
        default=None,
        description="Target maximum calories if requested. Otherwise null.",
    )
    target_protein: Optional[int] = Field(
        default=None,
        description="Target minimum protein in grams if requested. Otherwise null.",
    )
    target_carbs: Optional[int] = Field(
        default=None,
        description="Target maximum carbs in grams if requested. Otherwise null.",
    )
    target_servings: Optional[int] = Field(
        default=None,
        description="The number of people the user wants to feed or the desired serving size. Otherwise null.",
    )


class RecipeSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most appropriate recipe from the retrieved list."
    )


class SingleModification(BaseModel):
    action: Literal["add", "remove", "substitute", "reduce"] = Field(
        description=(
            "What to do with the ingredient: "
            "'add' to add a new ingredient, "
            "'remove' to remove one entirely, "
            "'substitute' to swap one for another, "
            "'reduce' to keep the ingredient but use less of it (e.g. 'less sweet', 'less salty', 'less butter'). "
            "IMPORTANT: use 'reduce' not 'remove' when the user wants less of something."
        )
    )
    old_ingredient_index: Optional[int] = Field(
        default=None,
        description="The 0-based integer index of the current ingredient to remove, substitute, or reduce. Null only when adding.",
    )
    ingredient_name: Optional[str] = Field(
        default=None,
        description="The exact ingredient name to remove, substitute, or reduce. Null ONLY when action is 'add'.",
    )
    new_ingredient_query: Optional[str] = Field(
        description="A search query for the new ingredient to pull from the database. Only for 'add' and 'substitute'. Null for 'remove' and 'reduce'."
    )
    estimated_grams: float = Field(
        description="Calculate the required weight of the NEW ingredient. Do NOT just copy the old weight blindly. (e.g., If replacing 100g of sugar with liquid stevia, the new weight should be much lower. If replacing 50g of fresh herbs with dried herbs, divide by 3). For 'remove', put 0."
    )


class RecipeModifications(BaseModel):
    modifications: List[SingleModification] = Field(
        description="A list of all ingredient modifications requested by the user or required to hit macro targets."
    )


class IngredientSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most logical ingredient for a cooking recipe. Pick raw/whole ingredients over processed ones if applicable."
    )


class BatchIngredientSelection(BaseModel):
    selections: List[int] = Field(
        description="For each pending ingredient query IN ORDER, the integer best_index chosen from its own options list. Use -1 if none of that query's options are a valid culinary ingredient."
    )


class RecipeSteps(BaseModel):
    acknowledgment: str = Field(
        description="A friendly, empathetic opening paragraph explaining WHAT was changed and explicitly acknowledging WHY (e.g., mentioning the user's allergy, diet, or macro goal). Do not use bullet points."
    )
    ingredients: List[str] = Field(
        description="A clean array of the updated ingredient strings. Merge original measurements (cups, tbsp) with the new ingredient names. Replace or drop removed items."
    )
    steps: List[str] = Field(
        description="A clean, logical array of cooking steps using ONLY the provided updated ingredients."
    )
