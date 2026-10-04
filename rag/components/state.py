from typing import List, Optional, Literal, Dict, Any, get_args
from pydantic import BaseModel, Field, model_validator, field_validator, ConfigDict
from langgraph.graph.message import MessagesState

MAX_MODIFICATION_RETRIES = 1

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

PrimaryGoal = Literal[
    "lose_weight", "gain_weight", "build_muscle",
    "balanced", "improve_health", "maintain_weight",
]
GenderLiteral = Literal["male", "female", "other"]
CookingSkill = Literal["beginner", "intermediate", "advanced"]


class UserProfile(BaseModel):
    """Standing, cross-session profile. Sent in by FastAPI each request.
    Name/email are intentionally NOT part of it (PII stays out of LLM prompts)."""
    model_config = ConfigDict(extra="ignore")

    # body / context
    age: Optional[int] = Field(default=None, ge=1, le=120)
    gender: Optional[GenderLiteral] = None
    weight_kg: Optional[float] = Field(default=None, gt=0)
    height_cm: Optional[float] = Field(default=None, gt=0)
    cooking_skill: Optional[CookingSkill] = None

    # goals — targets are PER DAY (matches the UI)
    primary_goal: Optional[PrimaryGoal] = None
    target_calories: Optional[int] = Field(default=None, ge=0)
    target_protein: Optional[int] = Field(default=None, ge=0)
    target_carbs: Optional[int] = Field(default=None, ge=0)
    target_fat: Optional[int] = Field(default=None, ge=0)
    meals_per_day: int = Field(default=3, ge=1, le=6)

    # HARD constraints (never violated)
    dietary_restrictions: List[str] = Field(default_factory=list)
    excluded_ingredients: List[str] = Field(default_factory=list)  # allergies / never include

    # SOFT preferences (ranking only)
    favorite_foods: List[str] = Field(default_factory=list)        # "spicy", "soup", "chicken"
    disliked_ingredients: List[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _legacy_diet_keys(cls, v):
        # old callers sent "diets" / "diet"
        if isinstance(v, dict) and not v.get("dietary_restrictions"):
            legacy = v.get("diets") or ([v["diet"]] if v.get("diet") not in (None, "None", "") else [])
            if legacy:
                v = {**v, "dietary_restrictions": legacy}
        return v

    @field_validator("dietary_restrictions", mode="before")
    @classmethod
    def _keep_known_diets(cls, v):
        if isinstance(v, str):
            v = [v]
        allowed = set(get_args(STRICT_DIETS))
        return list(dict.fromkeys(d for d in (v or []) if d in allowed))

    @field_validator(
        "excluded_ingredients", "favorite_foods", "disliked_ingredients",
        mode="before",
    )
    @classmethod
    def _clean_str_lists(cls, v):
        if isinstance(v, str):
            v = [v]
        return list(dict.fromkeys(str(x).strip().lower() for x in (v or []) if str(x).strip()))

DIET_RELAX_PRIORITY = [
    "Non-Alcoholic",
    "Alcoholic",
    "Pescetarian",
    "Vegetarian",
    "Vegan",
]

NEGATIVE_DIET_TAGS = {
    "Non-Alcoholic": "Alcoholic",
}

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
    behavioral_preferences: Optional[Dict[str, Any]]
    profile_updates: Optional[Dict[str, Any]]
    phase: Optional[PhaseLiteral]
    mode: str  # legacy compat: suggest | modify | clarify | discuss | candidates | detail
    search_query: str
    search_type: Optional[str]
    names_food: Optional[bool]
    beverage: Optional[str]
    diets: List[str]              # canonical, ordered, deduped
    diet: Optional[str]           # deprecated mirror = diets[0] if diets else None; kept for old readers
    excluded_ingredients: List[str]
    target_calories: Optional[int]
    target_protein: Optional[int]
    target_carbs: Optional[int]
    target_fat: Optional[int]
    target_servings: Optional[int]
    requests_ingredient_changes: Optional[bool]
    clarifying_question: Optional[str]
    retrieved_recipes: List[dict]
    candidate_recipes: List[dict]
    current_recipe: dict
    current_recipe_ingredients: List[dict]
    total_nutrition: dict
    seed_nutrition: Optional[dict]
    applied_modifications: Optional[List[str]]
    removed_raw_phrases: Optional[List[str]]
    validation_passed: Optional[bool]
    validation_feedback: Optional[str]
    suspected_violators: Optional[str]
    modification_plan: Optional[str]
    past_suggestions: List[str]
    substitution_map: Optional[Dict[str, Any]]
    ready_for_rag: Optional[bool]
    pending_criteria_notes: Optional[str]
    turn_action: Optional[TurnActionLiteral]
    selected_name_or_index: Optional[str]
    pending_modification_options: Optional[List[dict]]
    modification_context: Optional[Dict[str, Any]]
    propose_failed: Optional[bool]
    modification_retry_count: Optional[int]      # times propose_modifications was retried after a validation failure
    retrieval_retry_count: Optional[int]          # times retrieve_recipes was retried with relaxed filters
    attempted_strategy_label: Optional[str]       # which option we actually tried, for honest rejection messages
    prior_search_diagnostics: Optional[str]
    rejected_ingredient_ids: Optional[Dict[str, List[int]]]  # query (lowercased) -> IDs already shown & rejected
    proposed_modification_options: Optional[List[dict]] # For testing
    dropped_modification_options: Optional[List[dict]] # For testing
    resolved_modification_diet: Optional[str]  # For testing
    failed_searches: Optional[List[str]]   # For testing
    ingredient_resolution_log: Optional[List[Dict[str, Any]]]   # For testing
    raw_extracted_diet: Optional[str] # For testing

class DayMealPicks(BaseModel):
    """LLM pick of unique recipe ids for a day's three main meals."""

    breakfast: List[str] = Field(default_factory=list)
    lunch: List[str] = Field(default_factory=list)
    dinner: List[str] = Field(default_factory=list)


class RecipeAisleAssignment(BaseModel):
    """One aisle_key per ingredient line, same order as the input list."""

    aisle_keys: List[str] = Field(default_factory=list)


class AisleMergeItem(BaseModel):
    name: str
    quantity_text: str = ""
    source_indexes: List[int] = Field(default_factory=list)


class AisleMergeResult(BaseModel):
    """LLM decision of which same-aisle lines are one grocery item."""

    items: List[AisleMergeItem] = Field(default_factory=list)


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
    diets: Optional[List[STRICT_DIETS]] = Field(
        default_factory=list,
        description=(
            "ALL strict diets the user explicitly names (e.g. 'vegan and gluten free' → "
            "['Vegan', 'Gluten Free']). Each entry must be one of the allowed strict diets. "
            "NEVER infer a diet from an ingredient being discussed (see excluded_ingredients rule "
            "below). Empty list if none named."
        ),
    )
    excluded_ingredients: Optional[List[str]] = Field(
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
    target_fat: Optional[int] = Field(
        default=None,
        description="Target maximum fat in grams if requested. Otherwise null.",
    )
    target_servings: Optional[int] = Field(
        default=None,
        description="The number of people the user wants to feed or the desired serving size. Otherwise null.",
    )
    requests_ingredient_changes: Optional[bool] = Field(
        default=None,
        description=(
            "True ONLY if the user asks to change WHAT is in the dish: add, remove, or swap an ingredient, "
            "apply a diet, or hit a calorie/macro target. "
            "False if the message only selects a recipe and/or changes the number of servings, people, or "
            "portions. Scaling quantities up or down to fit a serving count is NOT an ingredient change. "
            "Otherwise null."
        ),
    )
    names_food: bool = Field(
        description=(
            "True when search_query is a dish name or concrete ingredients that a recipe must contain. "
            "False when the user named no dish and no ingredient, such as 'give me some recipe' or "
            "'something warm'."
        ),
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
    new_ingredient_display: Optional[str] = Field(
        default=None,
        description="Short plain everyday name (1-3 words) of the new ingredient, shown to the user, e.g. 'tofu' or 'olive oil'. Never the long database name. Null when there is no new ingredient.",
    )
    estimated_grams: float = Field(
        description="For 'add', the realistic weight of the new ingredient. For 'substitute', this is "
        "ignored — the new ingredient will use the same weight as what it replaces. For 'remove', put 0."
    )
    @model_validator(mode="after")
    def _normalize_action_consistency(self):
        # A "remove" that still carries a new_ingredient_query is a mislabeled
        # substitution (LLM said "remove X" but still named the replacement).
        # Reclassify rather than silently dropping the replacement ingredient.
        if self.action == "remove" and self.new_ingredient_query:
            self.action = "substitute"
        if self.action in ("remove", "reduce"):
            self.new_ingredient_query = None
        if self.action == "add":
            self.old_ingredient_index = None
        return self

class ModificationStrategy(BaseModel):
    rationale: str = Field(
        description="ONE sentence, max 15 words, explaining the approach this option will take to fit the request/diet/macros. No sub-clauses, no examples."
    )
    modifications: List[SingleModification] = Field(
        description="The concrete ingredient-level changes that carry out the rationale above."
    )
    label: str = Field(
        description="Short name (max ~6 words) summarizing the modifications above — must accurately reflect what they actually do, e.g. 'Swap butter for olive oil' or 'Remove butter entirely'."
    )

class ModificationStrategyOptions(BaseModel):
    options: List[ModificationStrategy] = Field(
        description=(
            "1-3 approaches to fulfill the request. Return EXACTLY 1 for a single sensible interpretation "
            "(plain removal/reduction, or a fully-specified substitute). Return 2-3 when real alternatives "
            "exist, differing in action or ingredient category (tofu vs. mushroom vs. lentils) — never "
            "just in wording for the same underlying substitute."
        )
    )

class ModificationCoherenceCheck(BaseModel):
    issue: Optional[str] = Field(
        default=None, description="If not coherent, a short explanation of the problem. Null if coherent."
    )
    is_coherent: bool = Field(
        description="True if this approach is culinarily sensible and does not conflict with the diet or macro targets."
    )

class MissedViolatorFix(BaseModel):
    """Targeted re-ask for a strategy that skipped one or more mandatory diet
    violators the first time around. Returns ONLY the new modification(s)
    needed to close the gap — never a full re-plan, never touches anything
    already handled."""
    modifications: List[SingleModification] = Field(
        default_factory=list,
        description=(
            "One modification per still-unaddressed violator listed in the reminder. "
            "Must use action 'remove' or 'substitute' and the exact flagged "
            "old_ingredient_index. Empty list ONLY if, on reflection, a listed item "
            "is not actually a violator."
        )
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
            "A realistic weight in grams for ONE SERVING of this ingredient (not the whole recipe, "
            "even if the recipe text shows whole-recipe quantities). Base it on category norms per "
            "serving: spices/seasonings ~2-5g, fresh herbs ~5-10g, aromatics (garlic/ginger) ~5-15g, "
            "liquids/sauces ~30-100g, dairy/cheese ~20-60g, proteins/mains ~100-150g, "
            "vegetables/fruit ~50-100g. Must be > 0."
        )
    )

class BatchIngredientSelection(BaseModel):
    selections: List[BatchSelectionItem] = Field(
        description="One entry per pending query, in order."
    )
    @model_validator(mode="after")
    def _dedupe_and_cap(self):
        # Defensive: keep at most one selection per query_index, first one wins.
        seen = set()
        deduped = []
        for sel in self.selections:
            if sel.query_index in seen:
                continue
            seen.add(sel.query_index)
            deduped.append(sel)
        self.selections = deduped
        return self
    
class RecipeSteps(BaseModel):
    acknowledgment: str = Field(
        description="A friendly opening, 2-3 sentences, explaining WHAT changed and WHY (allergy/diet/macro goal). Keep it warm but tight — no bullet points."
    )
    recipe_title: str = Field(
        description="Recipe name translated into the reply language."
    )
    # ingredients: List[str] = Field(
    #     description="Translated ingredient lines matching CURRENT INGREDIENTS (same count and amounts)."
    # )
    new_ingredient_usage: List[str] = Field(
        description=(
            "Plan BEFORE writing steps. One entry per item under NEW INGREDIENTS, formatted "
            "'<ingredient> -> Step N: <what is done with it>'. Raw meat, poultry or fish must be "
            "cooked in its own step (browned/seared until cooked through) before being combined. "
            "Empty list if NEW INGREDIENTS is 'None'."
        )
    )
    step_review: List[str] = Field(
        description="Clean, logical cooking steps using ONLY the updated ingredients, in the reply language. Follow step_review exactly: KEEP steps stay as written, REWRITE steps are rewritten as complete sentences, DROP steps are omitted. One step per original step (do not merge or split), one or two short sentences each, no semicolon chains. Every step number referenced in new_ingredient_usage must match what the step actually says."
    )
    steps: List[str] = Field(
        description="Clean, logical cooking steps using ONLY the updated ingredients, in the reply language. Follow step_review exactly: KEEP steps stay as written, REWRITE steps are rewritten as complete sentences, DROP steps are omitted. Keep each step to one clear sentence. Every step number referenced in new_ingredient_usage must match what the step actually says."
    )

class AmbiguousStepFix(BaseModel):
    """Minimal single-sentence rewrite — used ONLY to resolve a pronoun that now
    refers to a removed/substituted ingredient. Not a full steps regenerate."""
    fixed_step: str = Field(
        description="The corrected version of the ONE step provided, with the ambiguous "
        "pronoun replaced by the correct ingredient name. Keep everything else in the "
        "sentence identical — only fix the reference."
    )