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


_RECIPE_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_RECIPE_HEADING = re.compile(r"\*\*🍽️\s*(.+?)\s*(?:\(Modified\)|\(Đã chỉnh sửa\))?\s*\*\*")


def _shield_recipe_names(text: str) -> tuple[str, list[str]]:
    """Keep catalog recipe names out of the translator."""
    names = [match.group(1).strip() for match in _RECIPE_LINK.finditer(text)]
    names += [match.group(1).strip() for match in _RECIPE_HEADING.finditer(text)]
    saved: list[str] = []
    for name in sorted({name for name in names if name}, key=len, reverse=True):
        saved.append(name)
        text = text.replace(name, f"⟦N{len(saved) - 1}⟧")
    return text, saved


def _restore_recipe_names(text: str, saved: list[str]) -> str:
    for index, name in enumerate(saved):
        text = text.replace(f"⟦N{index}⟧", name)
    return text


def translate_texts(texts: list[str], language_code: str | None, target: str) -> list[str]:
    """Translate only when the session language is Vietnamese. Otherwise return the texts unchanged."""
    originals = [str(text if text is not None else "") for text in texts]
    if not is_vietnamese(language_code):
        return originals
    indexes = [i for i, text in enumerate(originals) if text.strip()]
    if not indexes:
        return originals
    from rag.components.models import small_llm, strip_thinking

    shielded = [_shield_recipe_names(originals[i]) for i in indexes]
    chunk = [text for text, _saved in shielded]
    saved_names = [saved for _text, saved in shielded]
    prompt = (
        f"Translate each string into {target}. Return ONLY a JSON array of the same length. "
        "Keep numbers, units, markdown, ids inside links, and tokens like ⟦N0⟧ unchanged. "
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
    for index, value, saved in zip(indexes, parsed, saved_names):
        if value.strip():
            out[index] = _restore_recipe_names(value, saved)
    return out

