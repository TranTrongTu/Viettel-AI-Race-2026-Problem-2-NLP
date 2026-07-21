"""Evaluate text/assertion extraction on drafts while leaving candidates unscored."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.io import read_json, write_json
from clinical_concepts.schema import ASSERTION_ENTITY_TYPES, ENTITY_TYPES
from scripts.evaluate_local import evaluate_directories


def _read_entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a list of entity objects")
    return value


def _entity_key(entity: dict[str, Any]) -> tuple[str, int, int, str]:
    position = entity.get("position", [-1, -1])
    return (
        str(entity.get("type", "")),
        int(position[0]),
        int(position[1]),
        str(entity.get("text", "")),
    )


def exact_span_analysis(
    gold_dir: str | Path,
    prediction_dir: str | Path,
    *,
    example_limit: int = 100,
) -> dict[str, Any]:
    gold_root = Path(gold_dir)
    prediction_root = Path(prediction_dir)
    names = sorted(
        {path.name for path in gold_root.glob("*.json")}
        | {path.name for path in prediction_root.glob("*.json")}
    )
    gold_counts: Counter[str] = Counter()
    prediction_counts: Counter[str] = Counter()
    match_counts: Counter[str] = Counter()
    assertion_scores: list[float] = []
    missing_examples: list[dict[str, Any]] = []
    extra_examples: list[dict[str, Any]] = []

    for name in names:
        gold = _read_entities(gold_root / name) if (gold_root / name).exists() else []
        predictions = (
            _read_entities(prediction_root / name)
            if (prediction_root / name).exists()
            else []
        )
        gold_by_key = {_entity_key(entity): entity for entity in gold}
        prediction_by_key = {_entity_key(entity): entity for entity in predictions}
        matched_keys = set(gold_by_key).intersection(prediction_by_key)
        for entity in gold:
            gold_counts[str(entity.get("type", ""))] += 1
        for entity in predictions:
            prediction_counts[str(entity.get("type", ""))] += 1
        for key in matched_keys:
            entity_type = key[0]
            match_counts[entity_type] += 1
            if entity_type in ASSERTION_ENTITY_TYPES:
                assertion_scores.append(
                    jaccard_similarity(
                        gold_by_key[key].get("assertions", []),
                        prediction_by_key[key].get("assertions", []),
                    )
                )

        if len(missing_examples) < example_limit:
            for key in sorted(set(gold_by_key) - matched_keys, key=lambda value: value[1]):
                entity = gold_by_key[key]
                missing_examples.append(
                    {
                        "file": name,
                        "text": entity.get("text"),
                        "type": entity.get("type"),
                        "position": entity.get("position"),
                        "assertions": entity.get("assertions", []),
                    }
                )
                if len(missing_examples) >= example_limit:
                    break
        if len(extra_examples) < example_limit:
            for key in sorted(set(prediction_by_key) - matched_keys, key=lambda value: value[1]):
                entity = prediction_by_key[key]
                extra_examples.append(
                    {
                        "file": name,
                        "text": entity.get("text"),
                        "type": entity.get("type"),
                        "position": entity.get("position"),
                        "assertions": entity.get("assertions", []),
                    }
                )
                if len(extra_examples) >= example_limit:
                    break

    by_type: dict[str, dict[str, float | int]] = {}
    for entity_type in sorted(ENTITY_TYPES):
        gold_count = gold_counts[entity_type]
        prediction_count = prediction_counts[entity_type]
        matched_count = match_counts[entity_type]
        precision = matched_count / prediction_count if prediction_count else 0.0
        recall = matched_count / gold_count if gold_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        by_type[entity_type] = {
            "gold": gold_count,
            "predicted": prediction_count,
            "exact_matches": matched_count,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    total_gold = sum(gold_counts.values())
    total_predictions = sum(prediction_counts.values())
    total_matches = sum(match_counts.values())
    precision = total_matches / total_predictions if total_predictions else 0.0
    recall = total_matches / total_gold if total_gold else 0.0
    return {
        "micro": {
            "gold": total_gold,
            "predicted": total_predictions,
            "exact_matches": total_matches,
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        },
        "by_type": by_type,
        "assertion_jaccard_on_exact_spans": (
            sum(assertion_scores) / len(assertion_scores) if assertion_scores else None
        ),
        "missing_examples": missing_examples,
        "extra_examples": extra_examples,
        "example_limit": example_limit,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--report-path", required=True)
    args = parser.parse_args()
    try:
        raw_report, warnings = evaluate_directories(args.gold_dir, args.pred_dir)
    except Exception as exc:
        print(f"Draft extraction evaluation failed: {exc}", file=sys.stderr)
        return 1

    aggregate = raw_report["aggregate"]
    exact_analysis = exact_span_analysis(args.gold_dir, args.pred_dir)
    report = {
        "evaluation_scope": "provisional extraction and assertion only",
        "candidate_metric_status": "not_scored_pending_expert_adjudication",
        "official_final_score": None,
        "text_score": aggregate["text_score"],
        "assertions_score": aggregate["assertions_score"],
        "extraction_assertion_mean": (
            aggregate["text_score"] + aggregate["assertions_score"]
        ) / 2,
        "file_count": aggregate["file_count"],
        "gold_entities": aggregate["gold_entities"],
        "predicted_entities": aggregate["predicted_entities"],
        "matched_entities": aggregate["matched_entities"],
        "matching_strategy": raw_report["matching_strategy"],
        "exact_span_analysis": exact_analysis,
        "warnings": warnings,
        "per_file": {
            name: {
                "text_score": values["text_score"],
                "assertions_score": values["assertions_score"],
                "gold_entities": values["gold_entities"],
                "predicted_entities": values["predicted_entities"],
                "matched_entities": values["matched_entities"],
            }
            for name, values in raw_report["files"].items()
        },
    }
    write_json(args.report_path, report)
    print(f"files={report['file_count']}")
    print(f"gold_entities={report['gold_entities']}")
    print(f"predicted_entities={report['predicted_entities']}")
    print(f"matched_entities={report['matched_entities']}")
    print(f"text_score={report['text_score']:.6f}")
    print(f"assertions_score={report['assertions_score']:.6f}")
    print(f"extraction_assertion_mean={report['extraction_assertion_mean']:.6f}")
    print(f"exact_span_f1={exact_analysis['micro']['f1']:.6f}")
    print("candidates_score=NOT_SCORED")
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
