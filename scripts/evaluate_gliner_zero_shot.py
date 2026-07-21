"""Evaluate local zero-shot GLiNER spans without exposing protected datasets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.gliner_extractor import (
    CLINICAL_GLINER_LABELS,
    DEFAULT_GLINER_LABELS,
    DISCOVERY_GLINER_LABELS,
    GlinerNerExtractor,
)
from clinical_concepts.schema import ENTITY_TYPES


PROTECTED_PARTS = {
    "public_audit",
    "shadow_private",
    "shadow_compromised_v1",
    "manual_holdout_v1",
    "manual_holdout_review_v1",
}


def _validate_evaluation_path(path: Path) -> None:
    resolved = path.resolve()
    if resolved == (ROOT / "input").resolve():
        raise ValueError("public input is not allowed for GLiNER selection")
    parts = {part.casefold() for part in resolved.parts}
    protected = parts & PROTECTED_PARTS
    if protected:
        raise ValueError(f"protected evaluation path is not allowed: {sorted(protected)}")


def _metrics(gold: set[tuple[int, int, str]], pred: set[tuple[int, int, str]]) -> dict[str, float | int]:
    true_positive = len(gold & pred)
    precision = true_positive / len(pred) if pred else 0.0
    recall = true_positive / len(gold) if gold else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "gold": len(gold),
        "predicted": len(pred),
        "true_positive": true_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--gold-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument(
        "--label-profile",
        choices=("simple", "clinical", "discovery"),
        default="simple",
    )
    parser.add_argument("--minimum-confidence", type=float, default=0.05)
    parser.add_argument("--maximum-words", type=int, default=300)
    parser.add_argument("--overlap-words", type=int, default=48)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    gold_dir = Path(args.gold_dir)
    _validate_evaluation_path(input_dir)
    _validate_evaluation_path(gold_dir)
    label_mapping = {
        "simple": DEFAULT_GLINER_LABELS,
        "clinical": CLINICAL_GLINER_LABELS,
        "discovery": DISCOVERY_GLINER_LABELS,
    }[args.label_profile]
    extractor = GlinerNerExtractor(
        args.model_dir,
        label_mapping=label_mapping,
        minimum_confidence=args.minimum_confidence,
        maximum_words=args.maximum_words,
        overlap_words=args.overlap_words,
    )

    records: list[tuple[set[tuple[int, int, str]], list[tuple[int, int, str, float]]]] = []
    for input_path in sorted(input_dir.glob("*.txt")):
        gold_path = gold_dir / f"{input_path.stem}.json"
        if not gold_path.is_file():
            raise FileNotFoundError(f"missing gold file for {input_path.stem}")
        text = input_path.read_text(encoding="utf-8")
        gold = {
            (int(entity["position"][0]), int(entity["position"][1]), str(entity["type"]))
            for entity in read_json(gold_path)
        }
        predictions = [
            (span.start, span.end, span.type, span.confidence)
            for span in extractor.extract(text)
        ]
        records.append((gold, predictions))

    thresholds = [round(value / 20.0, 2) for value in range(1, 19)]
    sweep: list[dict[str, object]] = []
    for threshold in thresholds:
        gold_all: set[tuple[int, int, str, int]] = set()
        pred_all: set[tuple[int, int, str, int]] = set()
        per_type_gold: dict[str, set[tuple[int, int, str, int]]] = defaultdict(set)
        per_type_pred: dict[str, set[tuple[int, int, str, int]]] = defaultdict(set)
        for document_index, (gold, predictions) in enumerate(records):
            for start, end, entity_type in gold:
                key = (start, end, entity_type, document_index)
                gold_all.add(key)
                per_type_gold[entity_type].add(key)
            for start, end, entity_type, confidence in predictions:
                if confidence < threshold:
                    continue
                key = (start, end, entity_type, document_index)
                pred_all.add(key)
                per_type_pred[entity_type].add(key)
        sweep.append(
            {
                "threshold": threshold,
                "aggregate": _metrics(gold_all, pred_all),
                "per_type": {
                    entity_type: _metrics(
                        per_type_gold[entity_type], per_type_pred[entity_type]
                    )
                    for entity_type in sorted(ENTITY_TYPES)
                },
            }
        )

    best_aggregate = max(
        sweep,
        key=lambda item: (
            float(item["aggregate"]["f1"]),
            float(item["aggregate"]["precision"]),
            float(item["threshold"]),
        ),
    )
    best_by_type = {}
    for entity_type in sorted(ENTITY_TYPES):
        selected = max(
            sweep,
            key=lambda item: (
                float(item["per_type"][entity_type]["f1"]),
                float(item["per_type"][entity_type]["precision"]),
                float(item["threshold"]),
            ),
        )
        best_by_type[entity_type] = {
            "threshold": selected["threshold"],
            **selected["per_type"][entity_type],
        }

    report = {
        "report_version": 1,
        "evaluation_role": "independent_zero_shot_gliner_selection",
        "model_dir": str(Path(args.model_dir).as_posix()),
        "label_profile": args.label_profile,
        "document_count": len(records),
        "inference_floor": args.minimum_confidence,
        "best_aggregate": best_aggregate,
        "best_by_type": best_by_type,
        "threshold_sweep": sweep,
        "contains_clinical_text": False,
        "contains_input_file_names": False,
    }
    write_json(args.report_path, report)
    print(json.dumps({
        "best_threshold": best_aggregate["threshold"],
        "best_aggregate": best_aggregate["aggregate"],
        "best_by_type": best_by_type,
        "report": args.report_path,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
