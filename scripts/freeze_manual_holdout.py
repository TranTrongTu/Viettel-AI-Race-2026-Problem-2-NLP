"""Seal or verify a manual holdout using validation and SHA-256 manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout import (
    freeze_manual_holdout,
    verify_frozen_holdout,
)


def _print_result(result: dict[str, object]) -> None:
    for key, value in result.items():
        print(f"{key}={json.dumps(value, ensure_ascii=True, sort_keys=True)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-root", default="data/manual_holdout_v1")
    parser.add_argument("--project-root", default=str(ROOT))
    parser.add_argument("--frozen-pipeline-version")
    parser.add_argument(
        "--reference-root",
        action="append",
        default=None,
        help="Repeat for each train/dev split used to detect leakage",
    )
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--validation-report", default="logs/manual_holdout_v1_validation.json")
    parser.add_argument("--confirm-seal", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        try:
            result = verify_frozen_holdout(
                args.holdout_root,
                project_root=args.project_root,
            )
        except Exception as exc:
            print(f"Holdout verification failed: {exc}", file=sys.stderr)
            return 2
        _print_result(result)
        return 0 if result["valid"] else 1

    if not args.confirm_seal:
        parser.error("--confirm-seal is required because freezing is a one-way operation")
    if not args.frozen_pipeline_version:
        parser.error("--frozen-pipeline-version is required when sealing")

    reference_roots = args.reference_root or ["data/synthetic/train", "data/dev"]
    try:
        result = freeze_manual_holdout(
            args.holdout_root,
            reference_roots=reference_roots,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            frozen_pipeline_version=args.frozen_pipeline_version,
            project_root=args.project_root,
            validation_report_path=args.validation_report,
        )
    except Exception as exc:
        print(f"Holdout freeze failed: {exc}", file=sys.stderr)
        return 1

    _print_result(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
