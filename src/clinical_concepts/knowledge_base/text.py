"""Normalization used only for lexical concept retrieval."""

from __future__ import annotations

import re
import unicodedata


TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
LETTER_NUMBER_BOUNDARY_RE = re.compile(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])")


def normalize_term(value: str) -> str:
    """Return a conservative, accent-insensitive retrieval representation."""

    if not isinstance(value, str):
        raise TypeError("value must be a string")

    value = value.replace("\u00b5", "u").replace("\u03bc", "u").casefold()
    value = DECIMAL_COMMA_RE.sub(".", value)
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_like = "".join(char for char in decomposed if not unicodedata.combining(char))
    ascii_like = LETTER_NUMBER_BOUNDARY_RE.sub(" ", ascii_like)
    return " ".join(TOKEN_RE.findall(ascii_like))


def term_tokens(value: str) -> tuple[str, ...]:
    normalized = normalize_term(value)
    return tuple(normalized.split()) if normalized else ()
