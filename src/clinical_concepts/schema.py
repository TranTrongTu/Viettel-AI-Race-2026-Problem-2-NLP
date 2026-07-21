"""Shared schema definitions for clinical concept outputs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


SYMPTOM = "TRIỆU_CHỨNG"
LAB_TEST = "TÊN_XÉT_NGHIỆM"
LAB_RESULT = "KẾT_QUẢ_XÉT_NGHIỆM"
DIAGNOSIS = "CHẨN_ĐOÁN"
MEDICATION = "THUỐC"

ENTITY_TYPES = frozenset({SYMPTOM, LAB_TEST, LAB_RESULT, DIAGNOSIS, MEDICATION})

IS_NEGATED = "isNegated"
IS_FAMILY = "isFamily"
IS_HISTORICAL = "isHistorical"

ASSERTIONS = frozenset({IS_NEGATED, IS_FAMILY, IS_HISTORICAL})
ASSERTION_ENTITY_TYPES = frozenset({SYMPTOM, DIAGNOSIS, MEDICATION})
OFFICIAL_PART2_ASSERTION_ENTITY_TYPES = ENTITY_TYPES
CANDIDATE_ENTITY_TYPES = frozenset({DIAGNOSIS, MEDICATION})


@dataclass(frozen=True, slots=True)
class Entity:
    """One extracted clinical concept aligned to the original input text."""

    text: str
    type: str
    position: tuple[int, int]
    assertions: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Entity":
        position = value.get("position")
        if not isinstance(position, list | tuple) or len(position) != 2:
            raise ValueError("position must be a two-item list")
        return cls(
            text=value.get("text", ""),
            type=value.get("type", ""),
            position=(int(position[0]), int(position[1])),
            assertions=list(value.get("assertions", [])),
            candidates=list(value.get("candidates", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "type": self.type,
            "candidates": list(self.candidates),
            "assertions": list(self.assertions),
            "position": [self.position[0], self.position[1]],
        }


@dataclass(frozen=True, slots=True)
class InternalSpan:
    """Internal extraction span before final JSON serialization."""

    start: int
    end: int
    text: str
    type: str
    source: str
    confidence: float
    metadata: dict[str, Any] = field(default_factory=dict)
