"""Audit benh.txt-style LLM drafts and export a synthetic robustness dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.draft_batch import export_draft_batch


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="benh.txt")
    parser.add_argument("--output-root", default="data/synthetic/llm_drafts_v1")
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--reference-root", action="append", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = export_draft_batch(
            args.source,
            args.output_root,
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            reference_roots=args.reference_root or ["data/synthetic/train", "data/dev"],
            force=args.force,
        )
    except Exception as exc:
        print(f"Draft import failed: {exc}", file=sys.stderr)
        return 2

    for key in (
        "document_count",
        "exported_document_count",
        "entity_count",
        "candidate_review_count",
        "error_count",
        "warning_count",
        "eligible_for_manual_holdout",
        "eligible_for_extraction_evaluation",
    ):
        print(f"{key}={json.dumps(report[key], ensure_ascii=True)}")
    print(f"report={Path(args.output_root) / 'audit_report.json'}")
    return 0 if report["exported_document_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
