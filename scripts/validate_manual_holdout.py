"""Validate manual holdout quality, provenance, split isolation, and KB codes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout import validate_manual_holdout
from clinical_concepts.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-root", default="data/manual_holdout_v1")
    parser.add_argument(
        "--reference-root",
        action="append",
        default=None,
        help="Repeat for each train/dev split used to detect leakage",
    )
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--report-path", default="logs/manual_holdout_v1_validation.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    if report_path.exists() and not args.force:
        parser.error(f"report already exists: {report_path}; pass --force to replace it")
    reference_roots = args.reference_root or ["data/synthetic/train", "data/dev"]
    try:
        report = validate_manual_holdout(
            args.holdout_root,
            reference_roots=reference_roots,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
        )
        write_json(report_path, report)
    except Exception as exc:
        print(f"Manual holdout validation failed: {exc}", file=sys.stderr)
        return 2

    for key, value in report["summary"].items():
        print(f"{key}={json.dumps(value, ensure_ascii=True)}")
    print(f"ready_to_freeze={json.dumps(report['ready_to_freeze'])}")
    print(f"report={report_path}")
    return 0 if report["ready_to_freeze"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
