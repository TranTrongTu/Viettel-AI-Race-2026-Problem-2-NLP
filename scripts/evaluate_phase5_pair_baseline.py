"""Evaluate the deterministic lexical baseline on Phase 5 pair groups."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.reranking.baseline import evaluate_pair_lexical_baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        default="data/processed/reranker/phase5_kb_pairs_v1.jsonl",
    )
    parser.add_argument(
        "--report-path",
        default="logs/phase5_pair_lexical_baseline_v1.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report_path = Path(args.report_path)
    if report_path.exists() and not args.force:
        parser.error(f"report already exists: {report_path}; pass --force to replace it")
    try:
        report = evaluate_pair_lexical_baseline(args.pairs)
        write_json(report_path, report)
    except Exception as exc:
        print(f"Phase 5 baseline evaluation failed: {exc}", file=sys.stderr)
        return 1
    overall = report["overall"]
    validation = report["by_split"]["synthetic_validation"]
    print(f"query_groups={overall['query_groups']}")
    print(f"overall_top1={overall['top_1_accuracy']:.6f}")
    print(f"overall_mrr={overall['mean_reciprocal_rank']:.6f}")
    print(f"validation_groups={validation['query_groups']}")
    print(f"validation_top1={validation['top_1_accuracy']:.6f}")
    print(f"validation_mrr={validation['mean_reciprocal_rank']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
