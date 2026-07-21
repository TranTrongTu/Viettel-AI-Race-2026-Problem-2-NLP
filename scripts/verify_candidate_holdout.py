"""Verify the Phase 5 candidate holdout seal without evaluating model quality."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.reranking.holdout import verify_candidate_holdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-dir", default="data/candidate_holdout_v1")
    args = parser.parse_args()
    try:
        result = verify_candidate_holdout(args.holdout_dir)
    except Exception as exc:
        print(f"Candidate holdout verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
