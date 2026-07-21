"""Create the editable human-review workspace for benh.txt LLM drafts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.holdout_review import prepare_holdout_review


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft-root", default="data/synthetic/llm_drafts_v1")
    parser.add_argument("--review-root", default="data/manual_holdout_review_v1")
    args = parser.parse_args()
    try:
        result = prepare_holdout_review(args.draft_root, args.review_root)
    except Exception as exc:
        print(f"Review preparation failed: {exc}", file=sys.stderr)
        return 2
    for key, value in result.items():
        print(f"{key}={json.dumps(value, ensure_ascii=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
