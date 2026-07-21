"""Build the sealed Phase 5 candidate holdout before reranker training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.reranking.holdout import build_candidate_holdout


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--training-pairs", default="data/processed/reranker/phase5_kb_pairs_v1.jsonl")
    parser.add_argument("--dev-annotations", default="data/dev/candidate_annotations.json")
    parser.add_argument("--output-dir", default="data/candidate_holdout_v1")
    parser.add_argument("--queries-per-vocabulary", type=int, default=150)
    parser.add_argument("--hard-negatives", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = build_candidate_holdout(
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            training_pairs=args.training_pairs,
            dev_annotations=args.dev_annotations,
            output_dir=args.output_dir,
            queries_per_vocabulary=args.queries_per_vocabulary,
            hard_negatives_per_query=args.hard_negatives,
            hard_negative_min_score=args.min_score,
            seed=args.seed,
            force=args.force,
        )
    except Exception as exc:
        print(f"Candidate holdout build failed: {exc}", file=sys.stderr)
        return 1
    print(f"sealed={str(report['sealed']).lower()}")
    print(f"pairs={report['pair_count']}")
    print(f"query_groups={report['query_group_count']}")
    print(f"pairs_sha256={report['pairs_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
