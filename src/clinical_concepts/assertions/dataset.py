"""Leakage-safe entity-centered dataset construction for assertion classification."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from clinical_concepts.assertions.rules import ASSERTION_ORDER
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.schema import (
    ASSERTION_ENTITY_TYPES,
    ASSERTIONS,
    ENTITY_TYPES,
    OFFICIAL_PART2_ASSERTION_ENTITY_TYPES,
)
from clinical_concepts.validator import validate_output_entities


ENTITY_START_MARKER = "[ENTITY]"
ENTITY_END_MARKER = "[/ENTITY]"
ALLOWED_DATASET_ROLES = frozenset(
    {"synthetic_train", "independent_dev", "official_train", "official_dev"}
)
PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
    }
)


@dataclass(frozen=True, slots=True)
class AssertionSample:
    sample_id: str
    document_id: str
    dataset_role: str
    entity_index: int
    entity_type: str
    entity_text: str
    position: tuple[int, int]
    context: str
    assertions: tuple[str, ...]
    labels: tuple[int, int, int]
    source_id: str

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["position"] = list(self.position)
        value["assertions"] = list(self.assertions)
        value["labels"] = list(self.labels)
        return value


def _validate_data_boundary(path: str | Path) -> None:
    value = Path(path)
    protected = PROTECTED_PATH_PARTS.intersection(part.casefold() for part in value.parts)
    if protected:
        raise ValueError(f"refusing protected assertion data path: {sorted(protected)}")


def render_entity_context(
    text: str,
    start: int,
    end: int,
    entity_type: str,
    *,
    left_chars: int = 220,
    right_chars: int = 220,
) -> str:
    if entity_type not in ENTITY_TYPES:
        raise ValueError(f"assertions do not apply to entity type {entity_type!r}")
    if not 0 <= start < end <= len(text):
        raise ValueError(f"invalid entity bounds [{start}, {end}) for text length {len(text)}")
    if min(left_chars, right_chars) < 0:
        raise ValueError("context character windows must be non-negative")
    context_start = max(0, start - left_chars)
    context_end = min(len(text), end + right_chars)
    left = text[context_start:start]
    mention = text[start:end]
    right = text[end:context_end]
    return (
        f"Loại thực thể: {entity_type}\nNgữ cảnh: "
        f"{left}{ENTITY_START_MARKER} {mention} {ENTITY_END_MARKER}{right}"
    )


def build_document_samples(
    document_id: str,
    text: str,
    entities: list[dict[str, Any]],
    *,
    dataset_role: str,
    source_id: str,
    left_chars: int = 220,
    right_chars: int = 220,
) -> list[AssertionSample]:
    if dataset_role not in ALLOWED_DATASET_ROLES:
        raise ValueError(f"unsupported assertion dataset role: {dataset_role!r}")
    issues = validate_output_entities(entities, text)
    if issues:
        raise ValueError(f"document {document_id} has invalid entities: {issues}")

    applicable_types = (
        OFFICIAL_PART2_ASSERTION_ENTITY_TYPES
        if dataset_role in {"official_train", "official_dev"}
        else ASSERTION_ENTITY_TYPES
    )
    samples: list[AssertionSample] = []
    for entity_index, entity in enumerate(entities):
        entity_type = str(entity["type"])
        if entity_type not in applicable_types:
            continue
        start, end = (int(value) for value in entity["position"])
        raw_assertions = entity.get("assertions", [])
        if not isinstance(raw_assertions, list):
            raise ValueError(f"document {document_id} entity {entity_index} assertions must be a list")
        unknown = sorted(set(raw_assertions) - ASSERTIONS)
        if unknown:
            raise ValueError(
                f"document {document_id} entity {entity_index} has unknown assertions {unknown}"
            )
        ordered = tuple(label for label in ASSERTION_ORDER if label in raw_assertions)
        labels = tuple(int(label in ordered) for label in ASSERTION_ORDER)
        samples.append(
            AssertionSample(
                sample_id=f"{source_id}:{document_id}:{entity_index}",
                document_id=document_id,
                dataset_role=dataset_role,
                entity_index=entity_index,
                entity_type=entity_type,
                entity_text=text[start:end],
                position=(start, end),
                context=render_entity_context(
                    text,
                    start,
                    end,
                    entity_type,
                    left_chars=left_chars,
                    right_chars=right_chars,
                ),
                assertions=ordered,
                labels=labels,  # type: ignore[arg-type]
                source_id=source_id,
            )
        )
    return samples


def export_assertion_dataset(
    input_dir: str | Path,
    labels_dir: str | Path,
    output_path: str | Path,
    *,
    dataset_role: str,
    source_id: str,
    report_path: str | Path,
    left_chars: int = 220,
    right_chars: int = 220,
    force: bool = False,
) -> dict[str, Any]:
    _validate_data_boundary(input_dir)
    _validate_data_boundary(labels_dir)
    _validate_data_boundary(output_path)
    if dataset_role not in ALLOWED_DATASET_ROLES:
        raise ValueError(f"dataset_role must be one of {sorted(ALLOWED_DATASET_ROLES)}")
    target = Path(output_path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to replace {target}; pass force=True")

    input_paths = iter_input_files(input_dir)
    if not input_paths:
        raise ValueError(f"no input documents found in {input_dir}")
    samples: list[AssertionSample] = []
    label_counts: Counter[str] = Counter()
    entity_type_counts: Counter[str] = Counter()
    empty_count = 0
    for input_path in input_paths:
        label_path = Path(labels_dir) / f"{input_path.stem}.json"
        if not label_path.is_file():
            raise FileNotFoundError(f"missing labels for {input_path.name}: {label_path}")
        text = read_input_text(input_path)
        entities = read_json(label_path)
        if not isinstance(entities, list) or not all(isinstance(item, dict) for item in entities):
            raise ValueError(f"{label_path} must contain a list of entity objects")
        document_samples = build_document_samples(
            input_path.stem,
            text,
            entities,
            dataset_role=dataset_role,
            source_id=source_id,
            left_chars=left_chars,
            right_chars=right_chars,
        )
        for sample in document_samples:
            label_counts.update(sample.assertions)
            entity_type_counts[sample.entity_type] += 1
            if not sample.assertions:
                empty_count += 1
        samples.extend(document_samples)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(sample.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            for sample in samples
        ),
        encoding="utf-8",
    )
    report = {
        "artifact_version": 1,
        "dataset_role": dataset_role,
        "source_id": source_id,
        "input_dir": str(Path(input_dir)).replace("\\", "/"),
        "labels_dir": str(Path(labels_dir)).replace("\\", "/"),
        "output_path": str(target).replace("\\", "/"),
        "document_count": len(input_paths),
        "sample_count": len(samples),
        "empty_assertion_count": empty_count,
        "label_counts": dict(sorted(label_counts.items())),
        "entity_type_counts": dict(sorted(entity_type_counts.items())),
        "assertion_order": list(ASSERTION_ORDER),
        "entity_markers": [ENTITY_START_MARKER, ENTITY_END_MARKER],
        "left_chars": left_chars,
        "right_chars": right_chars,
    }
    write_json(report_path, report)
    return report


def iter_assertion_samples(path: str | Path) -> Iterable[dict[str, Any]]:
    _validate_data_boundary(path)
    source = Path(path)
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{source}:{line_number} must contain an object")
        yield value
