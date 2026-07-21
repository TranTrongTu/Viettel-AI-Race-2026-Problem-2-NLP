"""Build leakage-safe positive and lexical hard-negative pairs for Phase 5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.reranking.dataset import build_reranker_pair_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--dev-annotations", default="data/dev/candidate_annotations.json")
    parser.add_argument(
        "--output-path",
        default="data/processed/reranker/phase5_kb_pairs_v1.jsonl",
    )
    parser.add_argument(
        "--report-path",
        default="logs/phase5_kb_pairs_v1.json",
    )
    parser.add_argument("--queries-per-vocabulary", type=int, default=600)
    parser.add_argument("--hard-negatives", type=int, default=3)
    parser.add_argument("--min-negative-score", type=float, default=0.05)
    parser.add_argument("--validation-percent", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = build_reranker_pair_dataset(
            icd_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            dev_annotations=args.dev_annotations,
            output_path=args.output_path,
            report_path=args.report_path,
            queries_per_vocabulary=args.queries_per_vocabulary,
            hard_negatives_per_query=args.hard_negatives,
            hard_negative_min_score=args.min_negative_score,
            validation_percent=args.validation_percent,
            seed=args.seed,
            force=args.force,
        )
    except Exception as exc:
        print(f"Phase 5 dataset build failed: {exc}", file=sys.stderr)
        return 1
    print(f"pairs={report['pair_count']}")
    print(f"query_groups={report['query_group_count']}")
    print("labels=" + json.dumps(report["label_counts"], sort_keys=True))
    print("splits=" + json.dumps(report["split_counts"], sort_keys=True))
    print(f"output_sha256={report['output_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
