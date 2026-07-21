"""Sentence-scoped assertion rules for the Phase 1 baseline."""

from __future__ import annotations

import re
from collections.abc import Iterable

from clinical_concepts.schema import (
    ASSERTION_ENTITY_TYPES,
    IS_FAMILY,
    IS_HISTORICAL,
    IS_NEGATED,
)

RULE_SOURCE = "general_clinical_assertion_cues_v1"
ASSERTION_ORDER = (IS_NEGATED, IS_FAMILY, IS_HISTORICAL)

NEGATION_RE = re.compile(
    r"(?iu)\b(?:không|chưa|phủ\s+nhận|âm\s+tính\s+với|without|denies?)\b"
)
FAMILY_RE = re.compile(
    r"(?iu)\b(?:gia\s+đình|family\s+history|fh|mẹ|bố|cha|anh\s+trai|"
    r"chị\s+gái|em\s+gái|cô\s+ruột|dì\s+ruột)\b"
)
HISTORICAL_RE = re.compile(
    r"(?iu)\b(?:tiền\s+sử|tiền\s+căn|trước\s+đây|đã\s+từng|hồ\s+sơ\s+cũ|"
    r"bệnh\s+án\s+trước|past\s+medical\s+history|pmh|home\s+medications?|"
    r"prior\s+to\s+admission|thuốc\s+cũ)\b"
)


def _sentence_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    left = max(text.rfind(".", 0, start), text.rfind("\n", 0, start), text.rfind(";", 0, start))
    right_candidates = [position for marker in (".", "\n", ";") if (position := text.find(marker, end)) >= 0]
    right = min(right_candidates) if right_candidates else len(text)
    return left + 1, right


def infer_assertions(
    text: str,
    start: int,
    end: int,
    entity_type: str,
    base_assertions: Iterable[str] = (),
) -> list[str]:
    if entity_type not in ASSERTION_ENTITY_TYPES:
        return []

    assertions = set(base_assertions)
    sentence_start, _ = _sentence_bounds(text, start, end)
    prefix = text[sentence_start:start]

    if NEGATION_RE.search(prefix):
        assertions.add(IS_NEGATED)
    if FAMILY_RE.search(prefix):
        assertions.add(IS_FAMILY)
    if HISTORICAL_RE.search(prefix):
        assertions.add(IS_HISTORICAL)
    return [assertion for assertion in ASSERTION_ORDER if assertion in assertions]


def rule_provenance() -> list[dict[str, object]]:
    return [
        {
            "name": "sentence_scoped_assertion_cues",
            "source": RULE_SOURCE,
            "applies_to": sorted(ASSERTION_ENTITY_TYPES),
        }
    ]
