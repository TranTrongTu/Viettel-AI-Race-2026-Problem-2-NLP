"""Train the offline Phase 5 candidate cross-encoder and report ablations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.reranking.training import (
    load_reranker_training_config,
    train_reranker,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase5_distilmbert_v1.json")
    parser.add_argument(
        "--output-dir",
        help="Write a retrained checkpoint outside the frozen release model directory",
    )
    parser.add_argument("--max-train-steps", type=int)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        config = load_reranker_training_config(args.config)
        if args.output_dir:
            config["output_dir"] = args.output_dir
        metadata = train_reranker(
            config,
            max_train_steps=args.max_train_steps,
            force=args.force,
        )
    except Exception as exc:
        print(f"Reranker training failed: {exc}", file=sys.stderr)
        return 1
    print(f"best_epoch={metadata['best_epoch']}")
    print(f"optimizer_steps={metadata['optimizer_steps']}")
    print(f"selected_hybrid_alpha={metadata['selected_hybrid_alpha']}")
    print(
        "validation_ablation="
        + json.dumps(
            {
                key: value["overall"]
                for key, value in metadata["validation_ablation"].items()
                if key in {"lexical_only", "model_only", "hybrid"}
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
