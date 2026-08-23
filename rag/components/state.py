from typing import List, Optional, Literal, Dict, Any
from pydantic import BaseModel, Field, field_validator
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
    "select_modification",
]

# Subset the LLM is actually allowed to choose from — "select_modification" is a
# deterministic-only transition set by classify_turn_node's code path, never by the model.
LLMTurnActionLiteral = Literal[
    "gather_more",
    "run_basic_rag",
    "select_recipe",
    "modify",
    "discuss",
    "new_search",
]

class SystemState(MessagesState):
    user_language: Optional[str]
    user_id: Optional[int]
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
    pending_modification_options: Optional[List[dict]]
    modification_context: Optional[Dict[str, Any]]
    propose_failed: Optional[bool]
    proposed_modification_options: Optional[List[dict]] # For testing
    dropped_modification_options: Optional[List[dict]] # For testing
    resolved_modification_diet: Optional[str]  # For testing

class DayMealPicks(BaseModel):
    """LLM pick of unique recipe ids for a day's three main meals."""

    breakfast: List[str] = Field(default_factory=list)
    lunch: List[str] = Field(default_factory=list)
    dinner: List[str] = Field(default_factory=list)


ShoppingAisleKey = Literal[
    "produce",
    "meat",
    "seafood",
    "dairy",
    "bakery",
    "pantry",
    "spices",
    "frozen",
    "other",
]


class MappedShoppingLine(BaseModel):
    """LLM map of one original recipe ingredient line onto a grocery item."""

    index: int
    key: str
    name: str
    aisle_key: str = "other"
    amount: float = 0
    unit: str = ""

    @field_validator("index", mode="before")
    @classmethod
    def coerce_index(cls, value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return -1

    @field_validator("amount", mode="before")
    @classmethod
    def coerce_amount(cls, value: Any) -> float:
        if value is None or value == "":
            return 0.0
        if isinstance(value, (int, float)):
            return max(float(value), 0.0)
        text = str(value).strip().replace(",", ".")
        try:
            return max(float(text), 0.0)
        except ValueError:
            pass
        if "/" in text:
            left, _, right = text.partition("/")
            try:
                return max(float(left.strip()) / float(right.strip()), 0.0)
            except ValueError:
                return 0.0
        return 0.0


class ShoppingListMapping(BaseModel):
    """One mapped row per input ingredient line, then code groups by key."""

    items: List[MappedShoppingLine] = Field(default_factory=list)


class ShoppingListSource(BaseModel):
    recipe_id: int
    recipe_title: str = ""
    servings: float = 1
    line: str = ""


class ShoppingListGroupedItem(BaseModel):
    key: str = ""
    name: str
    quantity_text: str = ""
    aisle_key: ShoppingAisleKey = "other"
    aisle: str = ""
    sources: List[ShoppingListSource] = Field(default_factory=list)


class ShoppingListAisleGroup(BaseModel):
    aisle_key: ShoppingAisleKey = "other"
    aisle: str = ""
    items: List[ShoppingListGroupedItem] = Field(default_factory=list)


class ShoppingListGroups(BaseModel):
    """LLM merge of recipe ingredient lines into aisle-grouped grocery items."""

    groups: List[ShoppingListAisleGroup] = Field(default_factory=list)


class TurnDecision(BaseModel):
    """Companion turn classifier — decides the next phase action."""

    action: LLMTurnActionLiteral = Field(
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
        description=(
            "If gather_more or selection is ambiguous, one short friendly question "
            "(max ~20 words). Else null. Do NOT write long explanations."
        ),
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
        description=(
            "Must be EXACTLY one of the allowed strict diets, and ONLY if the user explicitly names a diet "
            "or dietary restriction (e.g. 'make it vegan', 'gluten free version', 'I'm dairy free'). "
            "NEVER infer a diet from the ingredient being discussed — a request to reduce, remove, or swap a "
            "dairy/meat/gluten ingredient (e.g. 'less mayonnaise', 'reduce the milk', 'remove the bacon') is "
            "NOT a diet request unless the user separately states the diet. Otherwise, null."
        ),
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

class ModificationStrategy(BaseModel):
    label: str = Field(
        description="Short name for this approach (max ~6 words), e.g. 'Swap butter for olive oil' or 'Remove butter entirely'."
    )
    rationale: str = Field(
        description="One short sentence explaining why this approach fits the user's request, diet, and macro targets."
    )
    modifications: List[SingleModification] = Field(
        description="The concrete ingredient-level changes for this approach."
    )

class ModificationStrategyOptions(BaseModel):
    options: List[ModificationStrategy] = Field(
        description=(
            "1-3 approaches to fulfill the user's modification request. Return EXACTLY 1 option when the "
            "request has only one sensible interpretation — a plain removal, a plain reduction, or a "
            "fully-specified substitute (e.g. 'swap butter for olive oil'). Return 2-3 DISTINCT options "
            "only when there's a genuine fork in approach (e.g. a diet conversion or macro target can "
            "often be hit multiple structurally different ways). When you do return more than one, they "
            "must differ meaningfully in action, not just in which replacement ingredient is picked."
        )
    )

class ModificationCoherenceCheck(BaseModel):
    is_coherent: bool = Field(
        description="True if this approach is culinarily sensible and does not conflict with the diet or macro targets."
    )
    issue: Optional[str] = Field(
        default=None, description="If not coherent, a short explanation of the problem. Null if coherent."
    )

class RecipeModifications(BaseModel):
    modifications: List[SingleModification] = Field(
        description="A list of all ingredient modifications requested by the user or required to hit macro targets."
    )

class IngredientSelection(BaseModel):
    best_index: int = Field(
        description="The integer index of the most logical ingredient for a cooking recipe. Pick raw/whole ingredients over processed ones if applicable."
    )

class BatchSelectionItem(BaseModel):
    query_index: int = Field(description="Which pending query (in order) this selection is for.")
    best_index: int = Field(description="The integer best_index chosen from that query's own options list, or -1 if none are valid.")
    estimated_grams: float = Field(
        description=(
            "A realistic culinary weight in grams for THIS specific ingredient's role in the recipe. "
            "Base it on category norms: spices/seasonings ~2-5g, fresh herbs ~5-10g, "
            "aromatics (garlic/ginger) ~5-15g, liquids/sauces ~30-100g, dairy/cheese ~20-60g, "
            "proteins/mains ~100-150g, vegetables/fruit ~50-100g. Must be > 0."
        )
    )

class BatchIngredientSelection(BaseModel):
    selections: List[BatchSelectionItem] = Field(
        description="One entry per pending query, in order."
    )
class RecipeSteps(BaseModel):
    acknowledgment: str = Field(
        description="A friendly, empathetic opening paragraph explaining WHAT was changed and explicitly acknowledging WHY (e.g., mentioning the user's allergy, diet, or macro goal). Do not use bullet points."
    )
    recipe_title: str = Field(
        description="Recipe name translated into the reply language."
    )
    ingredients: List[str] = Field(
        description="Translated ingredient lines matching CURRENT INGREDIENTS (same count and amounts)."
    )
    steps: List[str] = Field(
        description="A clean, logical array of cooking steps using ONLY the provided updated ingredients, in the reply language."
    )
