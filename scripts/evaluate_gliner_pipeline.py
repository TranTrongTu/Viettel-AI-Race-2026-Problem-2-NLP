"""Run rule/GLiNER/hybrid ablation on an independent labeled dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clinical_concepts.io import write_json
from clinical_concepts.ner.gliner_extractor import (
    DISCOVERY_GLINER_LABELS,
    GlinerNerExtractor,
)
from clinical_concepts.ner.model_extractor import (
    parse_confidence_thresholds,
    parse_entity_types,
)
from scripts.evaluate_local import evaluate_directories
from scripts.evaluate_ner_ablation import ensure_independent_dev_path
from scripts.run_inference import run_directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--gold-dir", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--model-dir", default="models/ner/gliner-multi-v2.1")
    parser.add_argument("--minimum-confidence", type=float, default=0.1)
    parser.add_argument(
        "--minimum-confidence-by-type",
        type=parse_confidence_thresholds,
        default={},
    )
    parser.add_argument(
        "--model-candidate-gate-types",
        type=parse_entity_types,
        default=(),
    )
    parser.add_argument("--maximum-words", type=int, default=300)
    parser.add_argument("--overlap-words", type=int, default=48)
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    args = parser.parse_args()

    ensure_independent_dev_path(args.input_dir)
    ensure_independent_dev_path(args.gold_dir)
    extractor = GlinerNerExtractor(
        args.model_dir,
        label_mapping=DISCOVERY_GLINER_LABELS,
        minimum_confidence=args.minimum_confidence,
        minimum_confidence_by_type=args.minimum_confidence_by_type,
        maximum_words=args.maximum_words,
        overlap_words=args.overlap_words,
    )
    output_root = Path(args.output_root)
    modes = {}
    for mode in ("rule", "model", "hybrid"):
        output_dir = output_root / mode
        summary = run_directory(
            args.input_dir,
            output_dir,
            mode=mode,
            kb_span_mode="all",
            icd10_index=args.icd_index,
            rxnorm_index=args.rxnorm_index,
            model_extractor=extractor,
            model_candidate_gate_types=args.model_candidate_gate_types,
        )
        if summary.failed_files:
            raise RuntimeError(f"{mode} inference failed: {summary.failed_files}")
        evaluation, warnings = evaluate_directories(args.gold_dir, output_dir)
        modes[mode] = {
            "evaluation": evaluation,
            "warnings": warnings,
            "entity_count": summary.entity_count,
        }

    report = {
        "report_version": 1,
        "purpose": "independent_gliner_pipeline_ablation",
        "model_dir": str(Path(args.model_dir).as_posix()),
        "labels": DISCOVERY_GLINER_LABELS,
        "minimum_confidence": args.minimum_confidence,
        "minimum_confidence_by_type": args.minimum_confidence_by_type,
        "model_candidate_gate_types": list(args.model_candidate_gate_types),
        "kb_span_mode": "all",
        "modes": modes,
    }
    write_json(args.report_path, report)
    for mode, result in modes.items():
        aggregate = result["evaluation"]["aggregate"]
        print(
            f"{mode}: final={aggregate['final_score']:.6f} "
            f"text={aggregate['text_score']:.6f} "
            f"assertions={aggregate['assertions_score']:.6f} "
            f"candidates={aggregate['candidates_score']:.6f} "
            f"entities={result['entity_count']}"
        )
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
