"""Inspect lexical candidates and matched aliases from one generated index."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.knowledge_base import KnowledgeBaseIndex


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.0)
    parser.add_argument("queries", nargs="+")
    args = parser.parse_args()

    with KnowledgeBaseIndex(args.index) as index:
        payload = {
            "index": str(Path(args.index)).replace("\\", "/"),
            "metadata": index.metadata,
            "queries": [
                {
                    "text": query,
                    "matches": [
                        {
                            "code": match.code,
                            "preferred_name": match.preferred_name,
                            "matched_alias": match.matched_alias,
                            "concept_type": match.concept_type,
                            "score": round(match.score, 6),
                            "match_type": match.match_type,
                        }
                        for match in index.retrieve(
                            query,
                            limit=args.limit,
                            min_score=args.min_score,
                        )
                    ],
                }
                for query in args.queries
            ],
        }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
