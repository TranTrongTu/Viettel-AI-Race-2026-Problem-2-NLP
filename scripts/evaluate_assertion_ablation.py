"""Evaluate rule, model, and hybrid assertions on independent gold spans."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.assertions.classifier import (
    TransformerAssertionClassifier,
    evaluate_assertion_probabilities,
)
from clinical_concepts.assertions.dataset import PROTECTED_PATH_PARTS
from clinical_concepts.assertions.rules import ASSERTION_ORDER, infer_assertions
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.schema import ASSERTION_ENTITY_TYPES, InternalSpan
from clinical_concepts.validator import validate_output_entities


def _reject_protected(path: str | Path) -> None:
    protected = PROTECTED_PATH_PARTS.intersection(
        part.casefold() for part in Path(path).parts
    )
    if protected:
        raise ValueError(f"refusing protected assertion ablation path: {sorted(protected)}")


def _binary(assertions: set[str] | tuple[str, ...] | list[str]) -> list[int]:
    return [int(label in assertions) for label in ASSERTION_ORDER]


def evaluate_assertion_ablation(
    input_dir: str | Path,
    labels_dir: str | Path,
    classifier: TransformerAssertionClassifier,
) -> dict[str, Any]:
    _reject_protected(input_dir)
    _reject_protected(labels_dir)
    gold_rows: list[list[int]] = []
    predictions: dict[str, list[list[int]]] = {
        "rule": [],
        "model": [],
        "hybrid_union": [],
        "hybrid": [],
    }
    document_count = 0
    for input_path in iter_input_files(input_dir):
        text = read_input_text(input_path)
        label_path = Path(labels_dir) / f"{input_path.stem}.json"
        entities = read_json(label_path)
        if not isinstance(entities, list) or not all(isinstance(item, dict) for item in entities):
            raise ValueError(f"{label_path} must contain a list of entity objects")
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"invalid gold labels in {label_path}: {issues}")
        spans: list[InternalSpan] = []
        applicable_entities: list[dict[str, Any]] = []
        for entity in entities:
            entity_type = str(entity["type"])
            if entity_type not in ASSERTION_ENTITY_TYPES:
                continue
            start, end = (int(value) for value in entity["position"])
            spans.append(
                InternalSpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    type=entity_type,
                    source="gold_span_only",
                    confidence=1.0,
                    metadata={},
                )
            )
            applicable_entities.append(entity)
        model_results = classifier.predict(text, spans)
        for entity, span in zip(applicable_entities, spans):
            gold = set(str(value) for value in entity.get("assertions", []))
            rule = set(infer_assertions(text, span.start, span.end, span.type, ()))
            model_prediction = model_results.get((span.start, span.end, span.type))
            model = set(model_prediction.assertions if model_prediction is not None else ())
            gold_rows.append(_binary(gold))
            predictions["rule"].append(_binary(rule))
            predictions["model"].append(_binary(model))
            predictions["hybrid_union"].append(_binary(rule | model))
            predictions["hybrid"].append(
                _binary(rule | ({"isHistorical"} if "isHistorical" in model else set()))
            )
        document_count += 1
    if not gold_rows:
        raise ValueError("assertion ablation found no applicable gold entities")
    threshold = [0.5] * len(ASSERTION_ORDER)
    return {
        "artifact_version": 1,
        "evaluation_scope": "independent_gold_spans",
        "document_count": document_count,
        "sample_count": len(gold_rows),
        "assertion_order": list(ASSERTION_ORDER),
        "modes": {
            mode: evaluate_assertion_probabilities(rows, gold_rows, threshold)
            for mode, rows in predictions.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/dev/input")
    parser.add_argument("--labels-dir", default="data/dev/labels")
    parser.add_argument(
        "--model-dir",
        default="models/assertion/phase4-distilmbert-v2",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--report-path",
        default="logs/phase4_assertion_ablation_v1.json",
    )
    args = parser.parse_args()
    try:
        classifier = TransformerAssertionClassifier(
            args.model_dir,
            device=args.device,
            batch_size=args.batch_size,
        )
        report = evaluate_assertion_ablation(
            args.input_dir,
            args.labels_dir,
            classifier,
        )
        write_json(args.report_path, report)
    except Exception as exc:
        print(f"Assertion ablation failed: {exc}", file=sys.stderr)
        return 1
    for mode, metrics in report["modes"].items():
        print(
            f"{mode}: mean_jaccard={metrics['mean_jaccard']:.6f} "
            f"exact_set_accuracy={metrics['exact_set_accuracy']:.6f} "
            f"macro_f1={metrics['macro_f1']:.6f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
