"""Export gold entities as entity-centered multi-label assertion samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.assertions.dataset import (
    ALLOWED_DATASET_ROLES,
    export_assertion_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--dataset-role", choices=sorted(ALLOWED_DATASET_ROLES), required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--left-chars", type=int, default=220)
    parser.add_argument("--right-chars", type=int, default=220)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = export_assertion_dataset(
            args.input_dir,
            args.labels_dir,
            args.output_path,
            dataset_role=args.dataset_role,
            source_id=args.source_id,
            report_path=args.report_path,
            left_chars=args.left_chars,
            right_chars=args.right_chars,
            force=args.force,
        )
    except Exception as exc:
        print(f"Assertion export failed: {exc}", file=sys.stderr)
        return 1
    for key in ("document_count", "sample_count", "empty_assertion_count"):
        print(f"{key}={report[key]}")
    print(f"label_counts={json.dumps(report['label_counts'], ensure_ascii=False, sort_keys=True)}")
    print(f"output_path={report['output_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
