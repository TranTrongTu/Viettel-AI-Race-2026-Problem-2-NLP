"""Evaluate ICD-10/RxNorm mapping on adjudicated independent dev concepts."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.candidate_annotations import (
    ADJUDICATED,
    CandidateAnnotation,
    load_candidate_annotation_set,
)
from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.evaluation.matching import match_entities
from clinical_concepts.io import read_json, write_json
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES, DIAGNOSIS, MEDICATION


def _read_entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(entity, dict) for entity in value):
        raise ValueError(f"{path} must contain a list of objects")
    return value


def _string_list(entity: dict[str, Any], field: str) -> list[str]:
    value = entity.get(field, [])
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _row_metrics(row: dict[str, Any]) -> dict[str, float]:
    gold = set(row["gold_candidates"])
    prediction = row["predicted_candidates"]
    predicted_set = set(prediction)
    return {
        "mapped": float(bool(prediction)),
        "top_1": float(bool(gold.intersection(prediction[:1]))),
        "top_2": float(bool(gold.intersection(prediction[:2]))),
        "top_3": float(bool(gold.intersection(prediction[:3]))),
        "exact_set": float(gold == predicted_set),
        "jaccard": jaccard_similarity(gold, predicted_set),
    }


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "evaluated_occurrences": 0,
            "mapped_rate": 0.0,
            "top_k_accuracy": {"1": 0.0, "2": 0.0, "3": 0.0},
            "exact_set_accuracy": 0.0,
            "mean_jaccard": 0.0,
        }
    metrics = [_row_metrics(row) for row in rows]
    return {
        "evaluated_occurrences": len(rows),
        "mapped_rate": _mean(metric["mapped"] for metric in metrics),
        "top_k_accuracy": {
            "1": _mean(metric["top_1"] for metric in metrics),
            "2": _mean(metric["top_2"] for metric in metrics),
            "3": _mean(metric["top_3"] for metric in metrics),
        },
        "exact_set_accuracy": _mean(metric["exact_set"] for metric in metrics),
        "mean_jaccard": _mean(metric["jaccard"] for metric in metrics),
    }


def _summarize_unique_concepts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["type"], row["text"])].append(row)
    if not groups:
        return {
            "evaluated_unique_concepts": 0,
            "mapped_rate": 0.0,
            "top_k_accuracy": {"1": 0.0, "2": 0.0, "3": 0.0},
            "exact_set_accuracy": 0.0,
            "mean_jaccard": 0.0,
        }

    concept_metrics: list[dict[str, float]] = []
    for concept_rows in groups.values():
        occurrence_metrics = [_row_metrics(row) for row in concept_rows]
        concept_metrics.append(
            {
                name: _mean(metric[name] for metric in occurrence_metrics)
                for name in ("mapped", "top_1", "top_2", "top_3", "exact_set", "jaccard")
            }
        )
    return {
        "evaluated_unique_concepts": len(groups),
        "mapped_rate": _mean(metric["mapped"] for metric in concept_metrics),
        "top_k_accuracy": {
            "1": _mean(metric["top_1"] for metric in concept_metrics),
            "2": _mean(metric["top_2"] for metric in concept_metrics),
            "3": _mean(metric["top_3"] for metric in concept_metrics),
        },
        "exact_set_accuracy": _mean(metric["exact_set"] for metric in concept_metrics),
        "mean_jaccard": _mean(metric["jaccard"] for metric in concept_metrics),
    }


def _error_tags(gold: list[str], predicted: list[str], entity_found: bool) -> list[str]:
    if not entity_found:
        return ["missing_entity"]
    if not predicted:
        return ["no_candidates"]

    gold_set = set(gold)
    predicted_set = set(predicted)
    tags: list[str] = []
    overlap = gold_set.intersection(predicted_set)
    if not overlap:
        tags.append("no_gold_overlap")
    elif predicted[0] not in gold_set:
        tags.append("top_k_hit_wrong_top1")
    if predicted_set - gold_set:
        tags.append("extra_candidates")
    if gold_set - predicted_set:
        tags.append("missing_gold_candidates")
    return tags


def _load_codes(path: str | Path, expected_vocabulary: str) -> set[str]:
    index_path = Path(path)
    if not index_path.is_file():
        raise FileNotFoundError(f"knowledge-base index not found: {index_path}")
    connection = sqlite3.connect(f"file:{index_path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        vocabulary_row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'vocabulary'"
        ).fetchone()
        if vocabulary_row is None or expected_vocabulary not in str(vocabulary_row[0]):
            raise ValueError(f"{index_path} is not a {expected_vocabulary} index")
        return {str(row[0]) for row in connection.execute("SELECT code FROM concepts")}
    finally:
        connection.close()


def _validate_annotation_coverage(
    annotations: dict[tuple[str, str], CandidateAnnotation],
    gold_dir: Path,
) -> Counter[tuple[str, str]]:
    occurrences: Counter[tuple[str, str]] = Counter()
    for path in sorted(gold_dir.glob("*.json")):
        for entity in _read_entities(path):
            entity_type = str(entity.get("type", ""))
            if entity_type in CANDIDATE_ENTITY_TYPES:
                occurrences[(entity_type, str(entity.get("text", "")))] += 1
    missing = sorted(set(occurrences) - set(annotations))
    extra = sorted(set(annotations) - set(occurrences))
    if missing:
        raise ValueError(f"candidate mentions without annotations: {missing}")
    if extra:
        raise ValueError(f"annotations not present in gold labels: {extra}")
    return occurrences


def evaluate_candidate_directories(
    gold_dir: str | Path,
    prediction_dir: str | Path,
    annotations_path: str | Path,
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
) -> dict[str, Any]:
    annotation_set = load_candidate_annotation_set(annotations_path)
    annotations = annotation_set.by_key()
    gold_root = Path(gold_dir)
    prediction_root = Path(prediction_dir)
    occurrences = _validate_annotation_coverage(annotations, gold_root)
    known_codes = {
        DIAGNOSIS: _load_codes(icd_index, "ICD10"),
        MEDICATION: _load_codes(rxnorm_index, "RXNORM"),
    }

    rows: list[dict[str, Any]] = []
    unknown_codes: Counter[tuple[str, str]] = Counter()
    names = sorted(path.name for path in gold_root.glob("*.json"))
    if not names:
        raise ValueError(f"no gold JSON files found in {gold_root}")
    for name in names:
        gold = _read_entities(gold_root / name)
        prediction_path = prediction_root / name
        prediction = _read_entities(prediction_path) if prediction_path.exists() else []
        matches = {match.gold_index: match.prediction_index for match in match_entities(gold, prediction)}

        for predicted_entity in prediction:
            entity_type = str(predicted_entity.get("type", ""))
            if entity_type not in CANDIDATE_ENTITY_TYPES:
                continue
            for code in _string_list(predicted_entity, "candidates"):
                if code not in known_codes[entity_type]:
                    unknown_codes[(entity_type, code)] += 1

        for gold_index, gold_entity in enumerate(gold):
            key = (str(gold_entity.get("type", "")), str(gold_entity.get("text", "")))
            annotation = annotations.get(key)
            if annotation is None or annotation.status != ADJUDICATED:
                continue
            prediction_index = matches.get(gold_index)
            predicted_candidates = (
                _string_list(prediction[prediction_index], "candidates")
                if prediction_index is not None
                else []
            )
            gold_candidates = list(annotation.candidates)
            tags = _error_tags(gold_candidates, predicted_candidates, prediction_index is not None)
            rows.append(
                {
                    "file": name,
                    "text": annotation.text,
                    "type": annotation.type,
                    "position": gold_entity.get("position"),
                    "gold_candidates": gold_candidates,
                    "predicted_candidates": predicted_candidates,
                    "error_tags": tags,
                }
            )

    error_counts: Counter[str] = Counter(
        tag for row in rows for tag in row["error_tags"]
    )
    by_type = {
        entity_type: {
            "occurrence_micro": _summarize_rows(
                [row for row in rows if row["type"] == entity_type]
            ),
            "unique_concept_macro": _summarize_unique_concepts(
                [row for row in rows if row["type"] == entity_type]
            ),
        }
        for entity_type in sorted(CANDIDATE_ENTITY_TYPES)
    }
    review_queue = [
        {
            "text": annotation.text,
            "type": annotation.type,
            "occurrences": occurrences[annotation.key],
            "provisional_candidates": list(annotation.candidates),
            "rationale": annotation.rationale,
        }
        for annotation in annotation_set.annotations
        if annotation.status != ADJUDICATED
    ]
    return {
        "dataset_role": annotation_set.dataset_role,
        "annotation_version": annotation_set.metadata.get("annotation_version"),
        "annotation_blinded_to_model_predictions": annotation_set.metadata.get(
            "annotation_blinded_to_model_predictions"
        ),
        "primary_metric_scope": "adjudicated annotations only",
        "gold_dir": str(gold_root).replace("\\", "/"),
        "prediction_dir": str(prediction_root).replace("\\", "/"),
        "annotation_file": str(Path(annotations_path)).replace("\\", "/"),
        "annotation_summary": {
            "unique_concepts": len(annotations),
            "adjudicated_unique_concepts": sum(
                annotation.status == ADJUDICATED for annotation in annotations.values()
            ),
            "unresolved_unique_concepts": len(review_queue),
            "candidate_occurrences": sum(occurrences.values()),
            "adjudicated_occurrences": len(rows),
            "unresolved_occurrences": sum(item["occurrences"] for item in review_queue),
        },
        "occurrence_micro": _summarize_rows(rows),
        "unique_concept_macro": _summarize_unique_concepts(rows),
        "by_type": by_type,
        "error_taxonomy": dict(sorted(error_counts.items())),
        "unknown_knowledge_base_codes": [
            {"type": entity_type, "code": code, "occurrences": count}
            for (entity_type, code), count in sorted(unknown_codes.items())
        ],
        "errors": [row for row in rows if row["error_tags"]],
        "expert_review_queue": review_queue,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", default="data/dev/labels")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--annotations", default="data/dev/candidate_annotations.json")
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    if report_path.exists() and not args.force:
        parser.error(f"report already exists: {report_path}; pass --force to replace it")
    try:
        report = evaluate_candidate_directories(
            args.gold_dir,
            args.pred_dir,
            args.annotations,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
        )
    except Exception as exc:
        print(f"Candidate evaluation failed: {exc}", file=sys.stderr)
        return 1

    write_json(report_path, report)
    occurrence = report["occurrence_micro"]
    unique = report["unique_concept_macro"]
    print(f"adjudicated_occurrences={occurrence['evaluated_occurrences']}")
    print(f"occurrence_top1={occurrence['top_k_accuracy']['1']:.6f}")
    print(f"occurrence_top2={occurrence['top_k_accuracy']['2']:.6f}")
    print(f"occurrence_top3={occurrence['top_k_accuracy']['3']:.6f}")
    print(f"occurrence_jaccard={occurrence['mean_jaccard']:.6f}")
    print(f"unique_concepts={unique['evaluated_unique_concepts']}")
    print(f"unique_top1={unique['top_k_accuracy']['1']:.6f}")
    print(f"unique_top3={unique['top_k_accuracy']['3']:.6f}")
    print(f"unique_jaccard={unique['mean_jaccard']:.6f}")
    print(f"unknown_codes={len(report['unknown_knowledge_base_codes'])}")
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
