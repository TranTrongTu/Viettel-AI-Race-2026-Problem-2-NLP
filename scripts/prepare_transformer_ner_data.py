"""Retokenize audited NER records with a local fast model tokenizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.ner.transformer_data import export_transformer_features
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--tokenizer-path", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument(
        "--expand-entity-boundaries-to-tokens",
        action="store_true",
        help="Repair noisy spans that start or end inside a fast-tokenizer token",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        tokenizer = load_local_fast_tokenizer(args.tokenizer_path)
        if not tokenizer.is_fast:
            raise ValueError("selected tokenizer is not a fast tokenizer")
        report = export_transformer_features(
            args.source_path,
            args.output_path,
            tokenizer,
            max_length=args.max_length,
            stride=args.stride,
            expand_entity_boundaries=args.expand_entity_boundaries_to_tokens,
            report_path=args.report_path,
            force=args.force,
        )
    except Exception as exc:
        print(f"Transformer NER preparation failed: {exc}", file=sys.stderr)
        return 1
    for key, value in report.items():
        print(f"{key}={json.dumps(value, ensure_ascii=True, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
