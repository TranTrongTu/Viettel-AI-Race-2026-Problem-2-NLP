"""Promote a fully adjudicated LLM review workspace into manual_holdout_v1."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout_review import promote_reviewed_holdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", default="data/manual_holdout_review_v1")
    parser.add_argument("--holdout-root", default="data/manual_holdout_v1")
    parser.add_argument("--reference-root", action="append", default=None)
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--report-path", default="logs/manual_holdout_review_v1_validation.json")
    parser.add_argument("--confirm-promotion", action="store_true")
    args = parser.parse_args()
    if not args.confirm_promotion:
        parser.error("--confirm-promotion is required")
    try:
        result = promote_reviewed_holdout(
            args.review_root,
            args.holdout_root,
            reference_roots=args.reference_root or ["data/synthetic/train", "data/dev"],
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            validation_report_path=args.report_path,
        )
    except Exception as exc:
        print(f"Promotion failed: {exc}", file=sys.stderr)
        return 1
    for key, value in result.items():
        print(f"{key}={json.dumps(value, ensure_ascii=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
