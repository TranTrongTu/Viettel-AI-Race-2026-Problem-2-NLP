"""Inspect input clinical notes and write a lightweight data quality report."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import iter_input_files, read_input_text


PLACEHOLDER_RE = re.compile(r"\[[^\]]+\]")
DOUBLE_SPACE_RE = re.compile(r" {2,}")
PUNCT_JOIN_RE = re.compile(r"(?u)(?<=[A-Za-zÀ-ỹ])[,:;\.](?=[A-Za-zÀ-ỹ0-9])")
REPEATED_WORD_RE = re.compile(r"(?iu)\b([\wÀ-ỹ]+)\s+\1\b")
COMPACT_REPETITION_RE = re.compile(r"(?iu)\b([A-Za-zÀ-ỹ]{2,})\1\b")
LONG_TOKEN_RE = re.compile(r"(?u)\b[\wÀ-ỹ]{25,}\b")
VITAL_JOIN_RE = re.compile(r"(?iu)\b(?:VS|bp|spo2|rr|hr)?\s*\d{2,3}(?:\.\d+)?\s+\d{2,3}\d{2}\b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, help="Directory containing .txt input files")
    parser.add_argument("--report-path", required=True, help="JSON report path")
    return parser.parse_args()


def summarize_file(path: Path) -> dict[str, int]:
    text = read_input_text(path)

    return {
        "chars": len(text),
        "lines": text.count("\n") + 1 if text else 0,
        "placeholder_count": len(PLACEHOLDER_RE.findall(text)),
        "double_space_count": len(DOUBLE_SPACE_RE.findall(text)),
        "punct_join_count": len(PUNCT_JOIN_RE.findall(text)),
        "repeated_word_count": len(REPEATED_WORD_RE.findall(text)),
        "compact_repetition_count": len(COMPACT_REPETITION_RE.findall(text)),
        "long_token_count": len(LONG_TOKEN_RE.findall(text)),
        "vital_join_count": len(VITAL_JOIN_RE.findall(text)),
    }


def build_report(input_dir: Path) -> dict[str, Any]:
    files = iter_input_files(input_dir)
    summaries = [summarize_file(path) for path in files]
    lengths = [item["chars"] for item in summaries]
    line_counts = [item["lines"] for item in summaries]
    feature_names = [
        "placeholder_count",
        "double_space_count",
        "punct_join_count",
        "repeated_word_count",
        "compact_repetition_count",
        "long_token_count",
        "vital_join_count",
    ]

    return {
        "file_count": len(files),
        "char_length": {
            "min": min(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
            "mean": statistics.mean(lengths) if lengths else 0,
            "median": statistics.median(lengths) if lengths else 0,
        },
        "line_count": {
            "min": min(line_counts) if line_counts else 0,
            "max": max(line_counts) if line_counts else 0,
            "mean": statistics.mean(line_counts) if line_counts else 0,
            "median": statistics.median(line_counts) if line_counts else 0,
        },
        "structural_feature_totals": {
            name: sum(item[name] for item in summaries) for name in feature_names
        },
    }


def main() -> int:
    args = parse_args()
    report = build_report(Path(args.input_dir))
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote inspection report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
