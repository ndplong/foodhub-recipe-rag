"""Lexical overlap between a recipe query and a USDA ingredient name."""

from __future__ import annotations

import re

_STOP_TOKENS = {"and", "or", "the", "a", "an", "with"}
_OPTIONAL_TOKENS = {
    "smoked",
    "sweet",
    "hot",
    "mild",
    "spanish",
    "fresh",
    "dried",
    "frozen",
    "canned",
    "ground",
    "whole",
}


def query_tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z]+", str(text or "").lower())
    out: list[str] = []
    for token in tokens:
        if token in _STOP_TOKENS:
            continue
        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]
        out.append(token)
    return out


def name_covers_query(query: str, *names: str) -> bool:
    tokens = query_tokens(query)
    core = [token for token in tokens if token not in _OPTIONAL_TOKENS] or tokens
    if not core:
        return False
    haystack: set[str] = set()
    for name in names:
        haystack.update(query_tokens(name))
    return all(token in haystack for token in core)
