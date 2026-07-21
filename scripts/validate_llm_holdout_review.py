"""Validate human review and split isolation before holdout promotion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout_review import validate_holdout_review
from clinical_concepts.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", default="data/manual_holdout_review_v1")
    parser.add_argument("--reference-root", action="append", default=None)
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--report-path", default="logs/manual_holdout_review_v1_validation.json")
    args = parser.parse_args()
    try:
        report = validate_holdout_review(
            args.review_root,
            reference_roots=args.reference_root or ["data/synthetic/train", "data/dev"],
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
        )
        public_report = {key: value for key, value in report.items() if key != "promoted_labels"}
        write_json(args.report_path, public_report)
    except Exception as exc:
        print(f"Review validation failed: {exc}", file=sys.stderr)
        return 2
    for key, value in report["summary"].items():
        print(f"{key}={json.dumps(value, ensure_ascii=True)}")
    print(f"ready_to_promote={json.dumps(report['ready_to_promote'])}")
    print(f"report={args.report_path}")
    return 0 if report["ready_to_promote"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
