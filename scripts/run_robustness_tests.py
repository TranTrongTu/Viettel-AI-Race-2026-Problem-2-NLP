"""Evaluate a frozen pipeline on shadow-private data without per-file disclosure."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.scorer import ScoreBreakdown, score_corpus
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.pipeline import extract_entities
from clinical_concepts.validator import validate_output_entities

Extractor = Callable[[str], list[dict[str, Any]]]


def evaluate_shadow(
    input_dir: str | Path,
    gold_dir: str | Path,
    metadata_path: str | Path,
    *,
    extractor: Extractor = extract_entities,
) -> ScoreBreakdown:
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict) or metadata.get("dataset_role") != "shadow_private":
        raise ValueError("metadata must identify a shadow_private dataset")

    records: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    for input_path in iter_input_files(input_dir):
        gold_path = Path(gold_dir) / f"{input_path.stem}.json"
        if not gold_path.exists():
            raise FileNotFoundError(gold_path)
        text = read_input_text(input_path)
        gold = read_json(gold_path)
        prediction = extractor(text)
        gold_issues = validate_output_entities(gold, text)
        prediction_issues = validate_output_entities(prediction, text)
        if gold_issues or prediction_issues:
            raise ValueError(f"invalid gold or prediction for shadow record {input_path.name}")
        records.append((gold, prediction))

    return score_corpus(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/shadow_private/input")
    parser.add_argument("--gold-dir", default="data/shadow_private/labels")
    parser.add_argument("--metadata", default="data/shadow_private/dataset_metadata.json")
    parser.add_argument("--frozen-version", required=True)
    parser.add_argument("--summary-path", help="Optional aggregate-only JSON output")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.summary_path and Path(args.summary_path).exists():
        print(
            f"Shadow evaluation refused: summary already exists at {args.summary_path}",
            file=sys.stderr,
        )
        return 1
    try:
        score = evaluate_shadow(args.input_dir, args.gold_dir, args.metadata)
    except Exception as exc:
        print(f"Shadow evaluation failed: {exc}", file=sys.stderr)
        return 1

    summary = {
        "frozen_version": args.frozen_version,
        "file_count": score.file_count,
        "gold_entities": score.gold_entities,
        "predicted_entities": score.predicted_entities,
        "matched_entities": score.matched_entities,
        "text_score": score.text_score,
        "assertions_score": score.assertions_score,
        "candidates_score": score.candidates_score,
        "final_score": score.final_score,
    }
    for key, value in summary.items():
        print(f"{key}={value}")
    if args.summary_path:
        write_json(args.summary_path, summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
