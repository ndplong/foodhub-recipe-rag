"""ChatRequest / WelcomeRequest.language uses ISO 639-1 (2-letter) codes.

Primary today: vi, en. Any other valid 2-letter code is accepted and passed through.
"""

from __future__ import annotations

# Display names for LLM prompts (extend when needed)
_LANG_NAMES = {
    "vi": "Vietnamese",
    "en": "English",
}


def normalize_language_code(raw: str | None) -> str:
    """Return a 2-letter ISO 639-1 code; default 'en' if missing/invalid."""
    if not raw:
        return "en"
    code = str(raw).strip().lower()
    if len(code) == 2 and code.isalpha():
        return code
    return "en"


def reply_language_name(code: str | None) -> str:
    """Human-readable name for prompts; unknown codes stay as the ISO code."""
    code = normalize_language_code(code)
    return _LANG_NAMES.get(code, code)


def reply_language_from_state(state: dict) -> str:
    """Prompt-facing language label from state.user_language (ISO code)."""
    return reply_language_name(state.get("user_language"))


def is_vietnamese(code_or_name: str | None) -> bool:
    if not code_or_name:
        return False
    text = str(code_or_name).strip().lower()
    return text in {"vi", "vietnamese"}
