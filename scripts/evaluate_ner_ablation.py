"""Run rule/model/hybrid NER ablation on an independent development set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_concepts.io import read_json, write_json
from clinical_concepts.ner.model_extractor import (
    TransformerNerExtractor,
    parse_confidence_thresholds,
    parse_entity_types,
    parse_maximum_characters,
)
from scripts.evaluate_local import evaluate_directories
from scripts.run_inference import run_directory


PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
    }
)


def ensure_independent_dev_path(path: str | Path) -> None:
    value = Path(path)
    protected = PROTECTED_PATH_PARTS.intersection(part.casefold() for part in value.parts)
    if protected:
        raise ValueError(f"ablation refuses protected data path: {sorted(protected)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/dev/input")
    parser.add_argument("--gold-dir", default="data/dev/labels")
    parser.add_argument(
        "--output-root",
        default="outputs/phase3_distilmbert_v3_calibrated",
    )
    parser.add_argument(
        "--report-path",
        default="logs/phase3_distilmbert_v3_calibrated_ablation.json",
    )
    parser.add_argument(
        "--ner-model-dir",
        default="models/ner/phase3-distilmbert-v3",
    )
    parser.add_argument("--ner-device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--ner-batch-size", type=int, default=8)
    parser.add_argument("--ner-min-confidence", type=float)
    parser.add_argument(
        "--ner-min-confidence-by-type",
        type=parse_confidence_thresholds,
        default={},
        help="Comma-separated type=value thresholds; ASCII aliases are supported",
    )
    parser.add_argument(
        "--ner-maximum-characters-by-type",
        type=parse_maximum_characters,
        default={},
    )
    parser.add_argument(
        "--ner-reject-leading-punctuation",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--model-candidate-gate-types",
        type=parse_entity_types,
        default=(),
    )
    parser.add_argument(
        "--kb-span-mode",
        choices=("off", "rxnorm", "all"),
        default="off",
        help="Optional frozen-terminology span source applied consistently to all modes",
    )
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ensure_independent_dev_path(args.input_dir)
        ensure_independent_dev_path(args.gold_dir)
        model_extractor = TransformerNerExtractor(
            args.ner_model_dir,
            device=args.ner_device,
            batch_size=args.ner_batch_size,
            minimum_confidence=args.ner_min_confidence,
            minimum_confidence_by_type=args.ner_min_confidence_by_type,
            maximum_characters_by_type=args.ner_maximum_characters_by_type,
            reject_leading_punctuation=args.ner_reject_leading_punctuation,
        )
        icd_index = Path(args.icd_index)
        rxnorm_index = Path(args.rxnorm_index)
        output_root = Path(args.output_root)
        modes: dict[str, Any] = {}
        for mode in ("rule", "model", "hybrid"):
            output_dir = output_root / mode
            summary = run_directory(
                args.input_dir,
                output_dir,
                icd10_index=icd_index if icd_index.is_file() else None,
                rxnorm_index=rxnorm_index if rxnorm_index.is_file() else None,
                mode=mode,
                kb_span_mode=args.kb_span_mode,
                ner_model_dir=args.ner_model_dir,
                model_extractor=model_extractor,
                model_candidate_gate_types=args.model_candidate_gate_types,
            )
            if summary.failed_files:
                raise RuntimeError(f"{mode} inference failed: {summary.failed_files}")
            evaluation, warnings = evaluate_directories(args.gold_dir, output_dir)
            modes[mode] = {
                "run_summary": {
                    "input_count": summary.input_count,
                    "output_count": summary.output_count,
                    "failed_files": list(summary.failed_files),
                },
                "evaluation": evaluation,
                "warnings": warnings,
            }

        metadata_path = Path(args.ner_model_dir) / "ner_metadata.json"
        report = {
            "report_version": 1,
            "purpose": "phase3_independent_dev_ablation",
            "input_dir": str(Path(args.input_dir)).replace("\\", "/"),
            "gold_dir": str(Path(args.gold_dir)).replace("\\", "/"),
            "ner_model_dir": str(Path(args.ner_model_dir)).replace("\\", "/"),
            "kb_span_mode": args.kb_span_mode,
            "model_candidate_gate_types": list(args.model_candidate_gate_types),
            "ner_metadata": read_json(metadata_path),
            "ner_runtime": {
                "device": str(model_extractor.device),
                "batch_size": model_extractor.batch_size,
                "minimum_span_confidence": model_extractor.minimum_confidence,
                "minimum_span_confidence_by_type": (
                    model_extractor.minimum_confidence_by_type
                ),
                "maximum_characters_by_type": model_extractor.maximum_characters_by_type,
                "reject_leading_punctuation": model_extractor.reject_leading_punctuation,
            },
            "knowledge_base": {
                "icd_index": (
                    str(icd_index).replace("\\", "/") if icd_index.is_file() else None
                ),
                "rxnorm_index": (
                    str(rxnorm_index).replace("\\", "/")
                    if rxnorm_index.is_file()
                    else None
                ),
            },
            "modes": modes,
        }
        write_json(args.report_path, report)
    except Exception as exc:
        print(f"NER ablation failed: {exc}", file=sys.stderr)
        return 1

    for mode, result in modes.items():
        aggregate = result["evaluation"]["aggregate"]
        print(
            f"{mode}: final={aggregate['final_score']:.6f} "
            f"text={aggregate['text_score']:.6f} "
            f"assertions={aggregate['assertions_score']:.6f} "
            f"candidates={aggregate['candidates_score']:.6f}"
        )
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
