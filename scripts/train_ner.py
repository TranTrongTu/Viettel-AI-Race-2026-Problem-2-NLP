"""Fine-tune the local Phase 3 encoder for token classification."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.ner.training import load_training_config, train_token_classifier


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/phase3_distilmbert.json")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument(
        "--max-train-steps",
        type=int,
        help="Smoke-test override; omit for the configured full training run",
    )
    args = parser.parse_args()
    try:
        config = load_training_config(args.config)
        if args.output_dir:
            config["output_dir"] = args.output_dir
        if args.device:
            config["device"] = args.device
        if args.epochs is not None:
            config["epochs"] = args.epochs
        metadata = train_token_classifier(
            config,
            max_train_steps=args.max_train_steps,
        )
    except Exception as exc:
        print(f"NER training failed: {exc}", file=sys.stderr)
        return 1
    print(f"experiment_name={json.dumps(metadata['experiment_name'])}")
    print(f"device={json.dumps(metadata['device'])}")
    print(f"optimizer_steps={metadata['optimizer_steps']}")
    print(f"best_epoch={metadata['best_epoch']}")
    print(f"best_exact_span_f1={metadata['best_exact_span_f1']:.6f}")
    print(f"output_dir={json.dumps(config['output_dir'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
