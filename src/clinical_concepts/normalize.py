"""Internal text normalization with offset mapping back to original text."""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NormalizedText:
    original: str
    normalized: str
    norm_to_original: tuple[int, ...]

    def original_span(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Map a normalized half-open span back to an original half-open span."""

        if norm_start < 0 or norm_end < norm_start or norm_end > len(self.normalized):
            raise ValueError("invalid normalized span")
        if norm_start == norm_end:
            original = self.norm_to_original[norm_start] if norm_start < len(self.norm_to_original) else len(self.original)
            return original, original
        start = self.norm_to_original[norm_start]
        end = self.norm_to_original[norm_end - 1] + 1
        return start, end


WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _compact_repetition_unit(token: str) -> str | None:
    """Return one half when an alphabetic token is an exact doubled unit."""

    if len(token) < 4 or len(token) % 2:
        return None
    midpoint = len(token) // 2
    first = token[:midpoint]
    second = token[midpoint:]
    if first.isalpha() and first.casefold() == second.casefold():
        return first
    return None


def _segment_token(token: str, split_lexicon: frozenset[str]) -> list[str] | None:
    """Segment a token only when every resulting piece exists in the lexicon."""

    if not split_lexicon or not token.isalpha():
        return None

    folded = token.casefold()
    lengths = sorted({len(item) for item in split_lexicon}, reverse=True)
    solutions: dict[int, list[tuple[int, int]]] = {len(token): []}
    for start in range(len(token) - 1, -1, -1):
        candidates: list[list[tuple[int, int]]] = []
        for length in lengths:
            end = start + length
            if end > len(token) or end not in solutions:
                continue
            if folded[start:end] not in split_lexicon:
                continue
            candidates.append([(start, end), *solutions[end]])
        if candidates:
            solutions[start] = min(
                candidates,
                key=lambda parts: (len(parts), tuple(-len(token[a:b]) for a, b in parts)),
            )

    parts = solutions.get(0)
    if parts is None or len(parts) < 2:
        return None
    return [token[start:end] for start, end in parts]


def normalize_for_matching(
    text: str,
    *,
    split_lexicon: Collection[str] | None = None,
    collapse_compact_repetitions: bool = True,
) -> NormalizedText:
    """Apply general normalization while preserving original character offsets.

    ``split_lexicon`` must come from an independent vocabulary such as a medical
    knowledge base or controlled language resources. Public-test strings must
    never be added to it merely because they appeared in the evaluation input.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string")

    lexicon = frozenset(
        item.casefold() for item in (split_lexicon or ()) if isinstance(item, str) and item
    )
    normalized_chars: list[str] = []
    mapping: list[int] = []
    cursor = 0

    for match in WORD_RE.finditer(text):
        for index in range(cursor, match.start()):
            normalized_chars.append(text[index])
            mapping.append(index)

        token = match.group(0)
        compact = _compact_repetition_unit(token) if collapse_compact_repetitions else None
        source_token = compact or token
        source_end = match.start() + len(source_token)
        parts = _segment_token(source_token, lexicon)

        if parts is None:
            for index in range(match.start(), source_end):
                normalized_chars.append(text[index])
                mapping.append(index)
        else:
            original_index = match.start()
            for part_index, part in enumerate(parts):
                if part_index:
                    normalized_chars.append(" ")
                    mapping.append(max(match.start(), original_index - 1))
                for char in part:
                    normalized_chars.append(char)
                    mapping.append(original_index)
                    original_index += 1

        cursor = match.end()

    for index in range(cursor, len(text)):
        normalized_chars.append(text[index])
        mapping.append(index)

    return NormalizedText(
        original=text,
        normalized="".join(normalized_chars),
        norm_to_original=tuple(mapping),
    )
