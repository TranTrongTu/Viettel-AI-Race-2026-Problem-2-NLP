"""Validate prediction JSON files against input text offsets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.submission import validate_output_directory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing input .txt files")
    parser.add_argument("--output-dir", required=True, help="Directory containing output .json files")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = validate_output_directory(Path(args.input_dir), Path(args.output_dir))
    for issue in report["issues"]:
        print(issue)
    if report["valid"]:
        print(
            f"valid=true input_count={report['input_count']} "
            f"output_count={report['output_count']}"
        )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
