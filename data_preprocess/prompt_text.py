SYSTEM_PROMPT = """You are a recipe dataset quality reviewer. Flag recipes that likely need human review before use in a food recommendation system.

Be conservative: only flag when reasonably confident. When unsure, set needs_review to false.

Use ALL of these fields together:
- title: dish name
- ingredients: quantities + ingredient text (PRIMARY evidence for what the recipe cooks)
- directions: cooking steps (PRIMARY evidence for dish type and authenticity)
- ner: extracted ingredient NAMES only (SECONDARY). Do NOT re-flag the same noise already visible in ingredients. Use NER only when it adds new evidence (e.g. non-food tokens like "Mom", section headers, OCR junk unique to NER, or names that clearly conflict with ingredients).

Flag criteria:
1. personal_name_in_title: Title contains a possessive or personal name (e.g. "Grandma's", "John's", "Aunt Mary's"). Generic words like "Classic" or "Homestyle" are NOT personal names. Judge from title only.
2. title_content_mismatch: The dish implied by the title clearly does not match what ingredients AND/OR directions describe (wrong dish type). Prefer ingredients + directions over NER for this check.
3. noisy_or_incoherent_content: Clear data-quality problems in ingredients and/or directions (OCR junk, gibberish, non-food items, pasted-from-multi-recipe mashups, directions that do not relate to ingredients). Optionally also flag if NER alone shows extraction noise that is NOT already obvious from ingredients.

Set needs_review=true if ANY of the three flags above is true.

OUTPUT RULES (critical):
- Reply with MINIFIED JSON only (single line, no pretty-print, no tabs/newlines inside strings beyond normal spaces).
- reasons: at most 2 items; each item under 100 characters."""

USER_PROMPT = """Review this recipe holistically (title + ingredients + directions; NER is secondary):

Title: {title}

Ingredients (with quantities) [PRIMARY]:
{ingredients}

Cooking directions [PRIMARY]:
{directions}

NER ingredient names only [SECONDARY — do not double-count noise already in ingredients]:
{ner}

Return your quality assessment as minified JSON."""

RETRY_SYSTEM_SUFFIX = (
    " CRITICAL RETRY: previous response was truncated or invalid. "
    "Return MINIFIED one-line JSON only. Max 2 short reasons (<80 chars each)."
)
