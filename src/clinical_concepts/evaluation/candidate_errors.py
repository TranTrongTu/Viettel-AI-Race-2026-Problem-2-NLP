"""Candidate-level error analysis with incomplete-reference separation."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from clinical_concepts.evaluation.candidate_annotations import (
    ADJUDICATED,
    load_candidate_annotation_set,
)
from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.evaluation.matching import match_entities
from clinical_concepts.io import read_json
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES


PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
    }
)


def _validate_boundary(path: str | Path) -> None:
    protected = PROTECTED_PATH_PARTS.intersection(
        part.casefold() for part in Path(path).parts
    )
    if protected:
        raise ValueError(f"refusing protected candidate error path: {sorted(protected)}")


def _entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a list of entity objects")
    return value


def _strings(entity: dict[str, Any], field: str) -> list[str]:
    value = entity.get(field, [])
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _tags(
    gold: list[str],
    predicted: list[str],
    *,
    entity_found: bool,
    reference_complete: bool,
) -> list[str]:
    if not entity_found:
        return ["missing_entity"]
    if not reference_complete:
        return ["prediction_against_incomplete_reference"] if predicted else []
    if not predicted:
        return ["no_candidates"]
    gold_set = set(gold)
    predicted_set = set(predicted)
    tags: list[str] = []
    if not gold_set.intersection(predicted_set):
        tags.append("no_gold_overlap")
    elif predicted[0] not in gold_set:
        tags.append("top_k_hit_wrong_top1")
    if predicted_set - gold_set:
        tags.append("extra_candidates")
    if gold_set - predicted_set:
        tags.append("missing_gold_candidates")
    return tags


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "occurrences": len(rows),
        "mapped_rate": _mean(float(bool(row["predicted_candidates"])) for row in rows),
        "top_1_accuracy": _mean(
            float(bool(set(row["gold_candidates"]).intersection(row["predicted_candidates"][:1])))
            for row in rows
        ),
        "top_3_accuracy": _mean(
            float(bool(set(row["gold_candidates"]).intersection(row["predicted_candidates"][:3])))
            for row in rows
        ),
        "exact_set_accuracy": _mean(
            float(set(row["gold_candidates"]) == set(row["predicted_candidates"]))
            for row in rows
        ),
        "mean_jaccard": _mean(float(row["jaccard"]) for row in rows),
    }


def analyze_candidate_errors(
    gold_dir: str | Path,
    prediction_dir: str | Path,
    annotations_path: str | Path,
) -> dict[str, Any]:
    for path in (gold_dir, prediction_dir, annotations_path):
        _validate_boundary(path)
    gold_root = Path(gold_dir)
    prediction_root = Path(prediction_dir)
    annotations = load_candidate_annotation_set(annotations_path).by_key()
    names = sorted(path.name for path in gold_root.glob("*.json"))
    if not names:
        raise ValueError(f"no gold JSON files found in {gold_root}")

    rows: list[dict[str, Any]] = []
    unmatched_predictions = 0
    for name in names:
        gold = _entities(gold_root / name)
        prediction_path = prediction_root / name
        prediction = _entities(prediction_path) if prediction_path.is_file() else []
        matches = match_entities(gold, prediction)
        prediction_by_gold = {
            match.gold_index: match.prediction_index for match in matches
        }
        matched_prediction_indexes = {match.prediction_index for match in matches}
        unmatched_predictions += sum(
            index not in matched_prediction_indexes
            and str(entity.get("type", "")) in CANDIDATE_ENTITY_TYPES
            for index, entity in enumerate(prediction)
        )
        for gold_index, entity in enumerate(gold):
            entity_type = str(entity.get("type", ""))
            if entity_type not in CANDIDATE_ENTITY_TYPES:
                continue
            text = str(entity.get("text", ""))
            annotation = annotations.get((entity_type, text))
            status = annotation.status if annotation is not None else "missing_annotation"
            gold_candidates = _strings(entity, "candidates")
            prediction_index = prediction_by_gold.get(gold_index)
            predicted_candidates = (
                _strings(prediction[prediction_index], "candidates")
                if prediction_index is not None
                else []
            )
            reference_complete = status == ADJUDICATED and bool(gold_candidates)
            error_tags = _tags(
                gold_candidates,
                predicted_candidates,
                entity_found=prediction_index is not None,
                reference_complete=reference_complete,
            )
            rows.append(
                {
                    "file": name,
                    "text": text,
                    "type": entity_type,
                    "position": entity.get("position"),
                    "annotation_status": status,
                    "reference_complete": reference_complete,
                    "gold_candidates": gold_candidates,
                    "predicted_candidates": predicted_candidates,
                    "jaccard": jaccard_similarity(
                        set(gold_candidates), set(predicted_candidates)
                    ),
                    "error_tags": error_tags,
                }
            )

    complete_rows = [row for row in rows if row["reference_complete"]]
    incomplete_rows = [row for row in rows if not row["reference_complete"]]
    actionable_errors = [row for row in complete_rows if row["error_tags"]]
    diagnostics = [row for row in incomplete_rows if row["error_tags"]]
    error_counts = Counter(
        tag for row in actionable_errors for tag in row["error_tags"]
    )
    diagnostic_counts = Counter(tag for row in diagnostics for tag in row["error_tags"])
    return {
        "artifact_version": 1,
        "dataset_role": "independent_dev",
        "gold_dir": str(gold_root).replace("\\", "/"),
        "prediction_dir": str(prediction_root).replace("\\", "/"),
        "annotations_path": str(Path(annotations_path)).replace("\\", "/"),
        "primary_scope": "adjudicated occurrences with non-empty gold candidates",
        "all_candidate_occurrences": _summary(rows),
        "complete_reference_occurrences": _summary(complete_rows),
        "incomplete_reference_occurrences": _summary(incomplete_rows),
        "by_type_complete_reference": {
            entity_type: _summary(
                [row for row in complete_rows if row["type"] == entity_type]
            )
            for entity_type in sorted(CANDIDATE_ENTITY_TYPES)
        },
        "actionable_error_taxonomy": dict(sorted(error_counts.items())),
        "incomplete_reference_diagnostic_taxonomy": dict(
            sorted(diagnostic_counts.items())
        ),
        "unmatched_predicted_candidate_entities": unmatched_predictions,
        "actionable_errors": actionable_errors,
        "incomplete_reference_diagnostics": diagnostics,
    }
