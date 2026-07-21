"""Add non-binding confidence tiers and proposals to holdout candidate review."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout_review import triage_holdout_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", default="data/manual_holdout_review_v1")
    parser.add_argument("--report-path", default="logs/manual_holdout_review_v1_triage.json")
    parser.add_argument("--high-score", type=float, default=0.85)
    parser.add_argument("--minimum-margin", type=float, default=0.15)
    args = parser.parse_args()
    try:
        report = triage_holdout_review(
            args.review_root,
            args.report_path,
            high_score=args.high_score,
            minimum_margin=args.minimum_margin,
        )
    except Exception as exc:
        print(f"Candidate triage failed: {exc}", file=sys.stderr)
        return 2
    for key, value in report["summary"].items():
        print(f"{key}={json.dumps(value, ensure_ascii=True)}")
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
