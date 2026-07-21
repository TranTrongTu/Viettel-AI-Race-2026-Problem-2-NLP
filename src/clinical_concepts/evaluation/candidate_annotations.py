"""Validation helpers for independently authored candidate annotations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinical_concepts.io import read_json
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES, DIAGNOSIS, MEDICATION


ADJUDICATED = "adjudicated"
NEEDS_EXPERT_REVIEW = "needs_expert_review"
ANNOTATION_STATUSES = frozenset({ADJUDICATED, NEEDS_EXPERT_REVIEW})

_ICD_CODE = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")
_RXNORM_CODE = re.compile(r"^[0-9]+$")


@dataclass(frozen=True, slots=True)
class CandidateAnnotation:
    text: str
    type: str
    candidates: tuple[str, ...]
    status: str
    rationale: str
    evidence: tuple[dict[str, Any], ...]

    @property
    def key(self) -> tuple[str, str]:
        return self.type, self.text


@dataclass(frozen=True, slots=True)
class CandidateAnnotationSet:
    dataset_role: str
    annotations: tuple[CandidateAnnotation, ...]
    metadata: dict[str, Any]

    def by_key(self) -> dict[tuple[str, str], CandidateAnnotation]:
        return {annotation.key: annotation for annotation in self.annotations}


def _required_string(value: dict[str, Any], field: str, location: str) -> str:
    result = value.get(field)
    if not isinstance(result, str) or not result.strip():
        raise ValueError(f"{location}.{field} must be a non-empty string")
    return result.strip()


def _candidate_codes(value: dict[str, Any], entity_type: str, location: str) -> tuple[str, ...]:
    candidates = value.get("candidates")
    if (
        not isinstance(candidates, list)
        or not candidates
        or not all(isinstance(code, str) and code for code in candidates)
    ):
        raise ValueError(f"{location}.candidates must be a non-empty list of strings")
    if len(candidates) != len(set(candidates)):
        raise ValueError(f"{location}.candidates contains duplicate codes")

    pattern = _ICD_CODE if entity_type == DIAGNOSIS else _RXNORM_CODE
    invalid = [code for code in candidates if pattern.fullmatch(code) is None]
    if invalid:
        raise ValueError(f"{location}.candidates contains invalid codes: {invalid}")
    return tuple(candidates)


def parse_candidate_annotation_set(value: Any) -> CandidateAnnotationSet:
    if not isinstance(value, dict):
        raise ValueError("candidate annotation file must contain one JSON object")
    if value.get("schema_version") != 1:
        raise ValueError("candidate annotation schema_version must be 1")

    dataset_role = _required_string(value, "dataset_role", "root")
    if dataset_role != "independent_dev":
        raise ValueError("candidate annotations may be applied only to independent_dev")
    if value.get("public_test_used") is not False:
        raise ValueError("public_test_used must be explicitly false")
    if value.get("model_predictions_used_as_label_source") is not False:
        raise ValueError("model_predictions_used_as_label_source must be explicitly false")

    raw_annotations = value.get("annotations")
    if not isinstance(raw_annotations, list) or not raw_annotations:
        raise ValueError("annotations must be a non-empty list")

    annotations: list[CandidateAnnotation] = []
    seen: set[tuple[str, str]] = set()
    for index, raw in enumerate(raw_annotations):
        location = f"annotations[{index}]"
        if not isinstance(raw, dict):
            raise ValueError(f"{location} must be an object")
        text = _required_string(raw, "text", location)
        entity_type = _required_string(raw, "type", location)
        if entity_type not in CANDIDATE_ENTITY_TYPES:
            raise ValueError(f"{location}.type is not candidate-bearing: {entity_type}")
        status = _required_string(raw, "status", location)
        if status not in ANNOTATION_STATUSES:
            raise ValueError(f"{location}.status is invalid: {status}")
        candidates = _candidate_codes(raw, entity_type, location)
        rationale = _required_string(raw, "rationale", location)
        raw_evidence = raw.get("evidence")
        if not isinstance(raw_evidence, list) or not raw_evidence:
            raise ValueError(f"{location}.evidence must be a non-empty list")
        if not all(isinstance(item, dict) for item in raw_evidence):
            raise ValueError(f"{location}.evidence entries must be objects")

        annotation = CandidateAnnotation(
            text=text,
            type=entity_type,
            candidates=candidates,
            status=status,
            rationale=rationale,
            evidence=tuple(raw_evidence),
        )
        if annotation.key in seen:
            raise ValueError(f"duplicate candidate annotation: {annotation.key}")
        seen.add(annotation.key)
        annotations.append(annotation)

    return CandidateAnnotationSet(
        dataset_role=dataset_role,
        annotations=tuple(annotations),
        metadata={key: item for key, item in value.items() if key != "annotations"},
    )


def load_candidate_annotation_set(path: str | Path) -> CandidateAnnotationSet:
    return parse_candidate_annotation_set(read_json(path))
