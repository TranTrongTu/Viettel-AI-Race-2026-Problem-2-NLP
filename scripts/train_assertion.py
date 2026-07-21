"""Train and calibrate the offline Phase 4 multi-label assertion classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.assertions.training import (
    load_assertion_training_config,
    train_assertion_classifier,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase4_distilmbert_v1.json")
    parser.add_argument(
        "--output-dir",
        help="Write a retrained checkpoint outside the frozen release model directory",
    )
    parser.add_argument(
        "--max-train-steps",
        type=int,
        help="Smoke-test override; omit for the complete experiment",
    )
    args = parser.parse_args()
    try:
        config = load_assertion_training_config(args.config)
        if args.output_dir:
            config["output_dir"] = args.output_dir
        metadata = train_assertion_classifier(
            config,
            max_train_steps=args.max_train_steps,
        )
    except Exception as exc:
        print(f"Assertion training failed: {exc}", file=sys.stderr)
        return 1
    print(f"experiment={metadata['experiment_name']}")
    print(f"best_epoch={metadata['best_epoch']}")
    print(f"optimizer_steps={metadata['optimizer_steps']}")
    print(
        "selected_thresholds="
        + json.dumps(metadata["selected_thresholds"], ensure_ascii=False, sort_keys=True)
    )
    print(
        "best_dev_metrics="
        + json.dumps(metadata["best_dev_metrics"], ensure_ascii=False, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
