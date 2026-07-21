"""Validation for prediction JSON files."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from clinical_concepts.schema import ASSERTIONS, ENTITY_TYPES


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    path: str
    message: str


def validate_entity(entity: dict[str, Any], input_text: str, index: int) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    path = f"$[{index}]"

    text = entity.get("text")
    entity_type = entity.get("type")
    position = entity.get("position")

    if not isinstance(text, str):
        issues.append(ValidationIssue(f"{path}.text", "text must be a string"))
    if entity_type not in ENTITY_TYPES:
        issues.append(ValidationIssue(f"{path}.type", f"unknown type: {entity_type!r}"))

    if not isinstance(position, list) or len(position) != 2:
        issues.append(ValidationIssue(f"{path}.position", "position must be [start, end]"))
    elif not all(isinstance(value, int) for value in position):
        issues.append(ValidationIssue(f"{path}.position", "position values must be integers"))
    else:
        start, end = position
        if start < 0 or end < start or end > len(input_text):
            issues.append(ValidationIssue(f"{path}.position", "position is outside input text"))
        elif isinstance(text, str) and input_text[start:end] != text:
            issues.append(
                ValidationIssue(
                    f"{path}.position",
                    "input_text[start:end] does not match entity text",
                )
            )

    assertions = entity.get("assertions", [])
    if not isinstance(assertions, list):
        issues.append(ValidationIssue(f"{path}.assertions", "assertions must be a list"))
    else:
        for assertion in assertions:
            if assertion not in ASSERTIONS:
                issues.append(ValidationIssue(f"{path}.assertions", f"unknown assertion: {assertion!r}"))

    candidates = entity.get("candidates", [])
    if not isinstance(candidates, list):
        issues.append(ValidationIssue(f"{path}.candidates", "candidates must be a list"))
    else:
        for candidate in candidates:
            if not isinstance(candidate, str):
                issues.append(ValidationIssue(f"{path}.candidates", "candidate values must be strings"))

    return issues


def validate_output_entities(entities: Any, input_text: str) -> list[ValidationIssue]:
    if not isinstance(entities, list):
        return [ValidationIssue("$", "output must be a list")]

    issues: list[ValidationIssue] = []
    for index, entity in enumerate(entities):
        if not isinstance(entity, dict):
            issues.append(ValidationIssue(f"$[{index}]", "entity must be an object"))
            continue
        issues.extend(validate_entity(entity, input_text, index))
    return issues

