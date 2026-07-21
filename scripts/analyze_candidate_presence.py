"""Measure whether ontology candidates are a useful entity precision gate."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json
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


def ensure_independent_path(path: str | Path) -> None:
    parts = {part.casefold() for part in Path(path).parts}
    protected = sorted(parts.intersection(PROTECTED_PATH_PARTS))
    if protected:
        raise ValueError(f"candidate presence analysis refuses protected data: {protected}")


def _entity_key(entity: dict[str, Any]) -> tuple[int, int, str]:
    start, end = entity["position"]
    return int(start), int(end), str(entity["type"])


def _gate_metrics(predicted: int, matched: int, gold: int) -> dict[str, float | int]:
    precision = matched / predicted if predicted else 0.0
    recall = matched / gold if gold else 0.0
    return {
        "predicted": predicted,
        "exact_matches": matched,
        "precision": precision,
        "recall": recall,
        "f1": (
            2.0 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        ),
    }


def analyze_candidate_presence(
    gold_dir: str | Path,
    prediction_dir: str | Path,
) -> dict[str, Any]:
    gold_root = Path(gold_dir)
    prediction_root = Path(prediction_dir)
    aggregate: dict[str, dict[str, int]] = {
        entity_type: {
            "gold": 0,
            "predicted": 0,
            "matched": 0,
            "with_candidates": 0,
            "matched_with_candidates": 0,
            "without_candidates": 0,
            "matched_without_candidates": 0,
        }
        for entity_type in CANDIDATE_ENTITY_TYPES
    }
    names = sorted(path.name for path in gold_root.glob("*.json"))
    for name in names:
        gold = read_json(gold_root / name)
        prediction_path = prediction_root / name
        predictions = read_json(prediction_path) if prediction_path.is_file() else []
        gold_keys = {_entity_key(entity) for entity in gold}
        for entity in gold:
            entity_type = str(entity["type"])
            if entity_type in aggregate:
                aggregate[entity_type]["gold"] += 1
        for entity in predictions:
            entity_type = str(entity["type"])
            if entity_type not in aggregate:
                continue
            values = aggregate[entity_type]
            matched = _entity_key(entity) in gold_keys
            has_candidates = bool(entity.get("candidates", []))
            values["predicted"] += 1
            values["matched"] += int(matched)
            if has_candidates:
                values["with_candidates"] += 1
                values["matched_with_candidates"] += int(matched)
            else:
                values["without_candidates"] += 1
                values["matched_without_candidates"] += int(matched)

    by_type: dict[str, Any] = {}
    for entity_type, values in sorted(aggregate.items()):
        by_type[entity_type] = {
            **values,
            "keep_all": _gate_metrics(
                values["predicted"], values["matched"], values["gold"]
            ),
            "require_candidate": _gate_metrics(
                values["with_candidates"],
                values["matched_with_candidates"],
                values["gold"],
            ),
        }
    return {
        "report_version": 1,
        "purpose": "independent_candidate_presence_entity_gate_analysis",
        "gold_dir": str(gold_root).replace("\\", "/"),
        "prediction_dir": str(prediction_root).replace("\\", "/"),
        "file_count": len(names),
        "by_type": by_type,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--report-path", required=True)
    args = parser.parse_args()
    try:
        ensure_independent_path(args.gold_dir)
        ensure_independent_path(args.pred_dir)
        report = analyze_candidate_presence(args.gold_dir, args.pred_dir)
        write_json(args.report_path, report)
    except Exception as exc:
        print(f"Candidate presence analysis failed: {exc}", file=sys.stderr)
        return 1
    for entity_type, values in report["by_type"].items():
        safe_type = entity_type.encode("ascii", "backslashreplace").decode("ascii")
        before = values["keep_all"]
        after = values["require_candidate"]
        print(
            f"{safe_type}: before_f1={before['f1']:.6f} "
            f"after_f1={after['f1']:.6f} "
            f"dropped_exact={values['matched_without_candidates']}"
        )
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
