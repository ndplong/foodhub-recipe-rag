"""ChatRequest / WelcomeRequest.language uses ISO 639-1 (2-letter) codes.

Primary today: vi, en. Any other valid 2-letter code is accepted and passed through.
"""

from __future__ import annotations

import json
import re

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


def _parse_string_list(raw: str, expected: int) -> list[str] | None:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list) or len(parsed) != expected:
        return None
    out = []
    for item in parsed:
        if not isinstance(item, str) or not item.strip():
            return None
        out.append(" ".join(item.split()))
    return out


def translate_texts(texts: list[str], language_code: str | None, target: str) -> list[str]:
    """Translate only when the session language is Vietnamese. Otherwise return the texts unchanged."""
    originals = [str(text if text is not None else "") for text in texts]
    if not is_vietnamese(language_code):
        return originals
    indexes = [i for i, text in enumerate(originals) if text.strip()]
    if not indexes:
        return originals
    from rag.components.models import small_llm, strip_thinking

    chunk = [originals[i] for i in indexes]
    prompt = (
        f"Translate each string into {target}. Return ONLY a JSON array of the same length. "
        "Keep numbers, units, markdown, and ids inside links. "
        "A message that only picks a numbered option must be just those digits. "
        "Do not add or remove facts.\n"
        f"INPUT:\n{json.dumps(chunk, ensure_ascii=False)}"
    )
    try:
        reply = small_llm.invoke(prompt)
        parsed = _parse_string_list(strip_thinking(getattr(reply, "content", "") or ""), len(chunk))
    except Exception as exc:
        print(f"--- TRANSLATE {target}: {exc} ---")
        parsed = None
    if not parsed:
        return originals
    out = list(originals)
    for index, value in zip(indexes, parsed):
        if value.strip():
            out[index] = value
    return out

