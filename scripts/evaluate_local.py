"""Evaluate prediction JSON files against manually labeled development data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.scorer import score_corpus, score_record
from clinical_concepts.io import read_json, write_json
from clinical_concepts.schema import ASSERTION_ENTITY_TYPES, ENTITY_TYPES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", required=True, help="Directory containing gold .json files")
    parser.add_argument("--pred-dir", required=True, help="Directory containing prediction .json files")
    parser.add_argument("--report-path", help="Optional path for a detailed JSON report")
    parser.add_argument(
        "--assertion-scope",
        choices=("legacy", "all"),
        default="legacy",
        help="Types included in assertion scoring; Part 2 GT contains lab assertions",
    )
    return parser.parse_args()


def _read_entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(entity, dict) for entity in value):
        raise ValueError(f"{path} must contain a list of objects")
    return value


def evaluate_directories(
    gold_dir: str | Path,
    prediction_dir: str | Path,
    *,
    assertion_scope: str = "legacy",
) -> tuple[dict[str, Any], list[str]]:
    if assertion_scope == "legacy":
        assertion_entity_types = ASSERTION_ENTITY_TYPES
    elif assertion_scope == "all":
        assertion_entity_types = ENTITY_TYPES
    else:
        raise ValueError("assertion_scope must be 'legacy' or 'all'")
    gold_root = Path(gold_dir)
    prediction_root = Path(prediction_dir)
    names = sorted(
        {path.name for path in gold_root.glob("*.json")}
        | {path.name for path in prediction_root.glob("*.json")}
    )
    if not names:
        raise ValueError("no JSON files found in gold or prediction directories")

    records: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    per_file: dict[str, dict[str, float | int]] = {}
    warnings: list[str] = []
    for name in names:
        gold_path = gold_root / name
        prediction_path = prediction_root / name
        if not gold_path.exists():
            warnings.append(f"{name}: missing gold file; treating gold as empty")
        if not prediction_path.exists():
            warnings.append(f"{name}: missing prediction file; treating prediction as empty")

        gold = _read_entities(gold_path) if gold_path.exists() else []
        prediction = _read_entities(prediction_path) if prediction_path.exists() else []
        records.append((gold, prediction))
        per_file[name] = score_record(
            gold,
            prediction,
            assertion_entity_types=assertion_entity_types,
        ).to_dict()

    aggregate = score_corpus(
        records,
        assertion_entity_types=assertion_entity_types,
    )
    report: dict[str, Any] = {
        "matching_strategy": (
            "one-to-one within entity type; exact position first, then descending 1-WER"
        ),
        "assertion_scope": assertion_scope,
        "assertion_entity_types": sorted(assertion_entity_types),
        "aggregate": aggregate.to_dict(),
        "files": per_file,
    }
    return report, warnings


def main() -> int:
    args = parse_args()
    try:
        report, warnings = evaluate_directories(
            args.gold_dir,
            args.pred_dir,
            assertion_scope=args.assertion_scope,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)

    aggregate = report["aggregate"]
    print(f"files={aggregate['file_count']}")
    print(f"gold_entities={aggregate['gold_entities']}")
    print(f"predicted_entities={aggregate['predicted_entities']}")
    print(f"matched_entities={aggregate['matched_entities']}")
    print(f"text_score={aggregate['text_score']:.6f}")
    print(f"assertions_score={aggregate['assertions_score']:.6f}")
    print(f"candidates_score={aggregate['candidates_score']:.6f}")
    print(f"final_score={aggregate['final_score']:.6f}")

    if args.report_path:
        write_json(args.report_path, report)
        print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
