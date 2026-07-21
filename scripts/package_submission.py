"""Validate and create a deterministic output.zip submission archive."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.submission import create_submission_archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--zip-path", default="output.zip")
    parser.add_argument("--report-path", default="logs/submission_package.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = create_submission_archive(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            zip_path=args.zip_path,
            report_path=args.report_path,
            force=args.force,
        )
    except Exception as exc:
        print(f"Submission packaging failed: {exc}", file=sys.stderr)
        return 1
    print(f"files={report['file_count']}")
    print(f"archive_sha256={report['archive_sha256']}")
    print(f"archive_size={report['archive_size']}")
    print(f"archive={report['archive_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
