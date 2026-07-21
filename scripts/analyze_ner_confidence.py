"""Analyze exact-span confidence by entity type on an independent labeled set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.model_extractor import TransformerNerExtractor
from clinical_concepts.schema import ENTITY_TYPES


PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
    }
)


def ensure_independent_path(path: str | Path) -> None:
    parts = {part.casefold() for part in Path(path).parts}
    protected = sorted(parts.intersection(PROTECTED_PATH_PARTS))
    if protected:
        raise ValueError(f"confidence analysis refuses protected data: {protected}")


def _quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def confidence_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    scores = list(values)
    return {
        "count": len(scores),
        "minimum": min(scores) if scores else None,
        "q25": _quantile(scores, 0.25),
        "median": _quantile(scores, 0.5),
        "q75": _quantile(scores, 0.75),
        "maximum": max(scores) if scores else None,
    }


def threshold_metrics(
    records: Iterable[tuple[float, bool]],
    *,
    gold_count: int,
    thresholds: Iterable[float],
) -> list[dict[str, float | int]]:
    values = list(records)
    trials: list[dict[str, float | int]] = []
    for threshold in thresholds:
        kept = [matched for confidence, matched in values if confidence >= threshold]
        true_positive = sum(kept)
        predicted = len(kept)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / gold_count if gold_count else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        beta_squared = 0.25
        f_half = (
            (1.0 + beta_squared)
            * precision
            * recall
            / (beta_squared * precision + recall)
            if precision + recall
            else 0.0
        )
        trials.append(
            {
                "threshold": threshold,
                "predicted": predicted,
                "true_positive": true_positive,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "f0_5": f_half,
            }
        )
    return trials


def _structure_trial(
    records: Iterable[dict[str, Any]],
    *,
    gold_count: int,
    threshold: float,
    maximum_characters: int | None,
) -> dict[str, float | int | None]:
    kept = [
        record
        for record in records
        if float(record["confidence"]) >= threshold
        and not bool(record["leading_punctuation"])
        and (
            maximum_characters is None
            or int(record["character_length"]) <= maximum_characters
        )
    ]
    true_positive = sum(bool(record["matched"]) for record in kept)
    precision = true_positive / len(kept) if kept else 0.0
    recall = true_positive / gold_count if gold_count else 0.0
    return {
        "maximum_characters": maximum_characters,
        "predicted": len(kept),
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
    }


def analyze(
    input_dir: str | Path,
    gold_dir: str | Path,
    extractor: TransformerNerExtractor,
) -> dict[str, Any]:
    input_root = Path(input_dir)
    gold_root = Path(gold_dir)
    records: dict[str, list[dict[str, Any]]] = {
        entity_type: [] for entity_type in ENTITY_TYPES
    }
    gold_counts = {entity_type: 0 for entity_type in ENTITY_TYPES}
    file_count = 0
    for input_path in sorted(input_root.glob("*.txt")):
        label_path = gold_root / f"{input_path.stem}.json"
        if not label_path.is_file():
            raise FileNotFoundError(f"missing label file: {label_path}")
        labels = read_json(label_path)
        if not isinstance(labels, list):
            raise ValueError(f"{label_path} must contain an entity list")
        gold_keys: set[tuple[int, int, str]] = set()
        for entity in labels:
            position = entity["position"]
            key = (int(position[0]), int(position[1]), str(entity["type"]))
            gold_keys.add(key)
            gold_counts[key[2]] += 1
        text = input_path.read_text(encoding="utf-8")
        for span in extractor.extract(text):
            key = (span.start, span.end, span.type)
            records[span.type].append(
                {
                    "confidence": span.confidence,
                    "matched": key in gold_keys,
                    "character_length": span.end - span.start,
                    "leading_punctuation": span.text[:1] in {",", ";", ":"},
                }
            )
        file_count += 1

    thresholds = [
        0.0,
        0.5,
        0.6,
        0.7,
        0.8,
        0.85,
        0.9,
        0.92,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.99,
    ]
    by_type: dict[str, Any] = {}
    for entity_type in sorted(ENTITY_TYPES):
        type_records = records[entity_type]
        confidence_records = [
            (float(record["confidence"]), bool(record["matched"]))
            for record in type_records
        ]
        trials = threshold_metrics(
            confidence_records,
            gold_count=gold_counts[entity_type],
            thresholds=thresholds,
        )
        selected = max(
            trials,
            key=lambda trial: (
                trial["f0_5"],
                trial["precision"],
                trial["f1"],
                -trial["threshold"],
            ),
        )
        by_type[entity_type] = {
            "gold": gold_counts[entity_type],
            "predicted_at_zero": len(type_records),
            "exact_at_zero": sum(bool(record["matched"]) for record in type_records),
            "true_positive_confidence": confidence_summary(
                float(record["confidence"])
                for record in type_records
                if bool(record["matched"])
            ),
            "false_positive_confidence": confidence_summary(
                float(record["confidence"])
                for record in type_records
                if not bool(record["matched"])
            ),
            "true_positive_character_length": confidence_summary(
                float(record["character_length"])
                for record in type_records
                if bool(record["matched"])
            ),
            "false_positive_character_length": confidence_summary(
                float(record["character_length"])
                for record in type_records
                if not bool(record["matched"])
            ),
            "trials": trials,
            "selected_precision_threshold": selected,
            "selected_threshold_structure_trials": [
                _structure_trial(
                    type_records,
                    gold_count=gold_counts[entity_type],
                    threshold=float(selected["threshold"]),
                    maximum_characters=maximum,
                )
                for maximum in (20, 30, 40, 50, 60, 80, 120, None)
            ],
        }
    return {
        "report_version": 1,
        "purpose": "independent_type_specific_ner_confidence_analysis",
        "input_dir": str(input_root).replace("\\", "/"),
        "gold_dir": str(gold_root).replace("\\", "/"),
        "file_count": file_count,
        "model_dir": str(extractor.model_dir).replace("\\", "/"),
        "by_type": by_type,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--gold-dir", required=True)
    parser.add_argument("--model-dir", default="models/ner/phase3-distilmbert-v3")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--report-path", required=True)
    args = parser.parse_args()
    try:
        ensure_independent_path(args.input_dir)
        ensure_independent_path(args.gold_dir)
        extractor = TransformerNerExtractor(
            args.model_dir,
            device=args.device,
            batch_size=args.batch_size,
            minimum_confidence=0.0,
        )
        report = analyze(args.input_dir, args.gold_dir, extractor)
        write_json(args.report_path, report)
    except Exception as exc:
        print(f"NER confidence analysis failed: {exc}", file=sys.stderr)
        return 1
    for entity_type, values in report["by_type"].items():
        selected = values["selected_precision_threshold"]
        safe_type = entity_type.encode("ascii", "backslashreplace").decode("ascii")
        print(
            f"{safe_type}: threshold={selected['threshold']:.2f} "
            f"precision={selected['precision']:.6f} "
            f"recall={selected['recall']:.6f} f0.5={selected['f0_5']:.6f}"
        )
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
