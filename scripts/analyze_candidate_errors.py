"""Separate actionable candidate mapping errors from incomplete dev references."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.candidate_errors import analyze_candidate_errors
from clinical_concepts.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold-dir", default="data/dev/labels")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--annotations", default="data/dev/candidate_annotations.json")
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    report_path = Path(args.report_path)
    if report_path.exists() and not args.force:
        parser.error(f"report already exists: {report_path}; pass --force to replace it")
    try:
        report = analyze_candidate_errors(
            args.gold_dir,
            args.pred_dir,
            args.annotations,
        )
        write_json(report_path, report)
    except Exception as exc:
        print(f"Candidate error analysis failed: {exc}", file=sys.stderr)
        return 1
    complete = report["complete_reference_occurrences"]
    incomplete = report["incomplete_reference_occurrences"]
    print(f"complete_occurrences={complete['occurrences']}")
    print(f"complete_top1={complete['top_1_accuracy']:.6f}")
    print(f"complete_jaccard={complete['mean_jaccard']:.6f}")
    print(f"actionable_errors={len(report['actionable_errors'])}")
    print(f"incomplete_occurrences={incomplete['occurrences']}")
    print(
        "incomplete_diagnostics="
        + json.dumps(
            report["incomplete_reference_diagnostic_taxonomy"],
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
