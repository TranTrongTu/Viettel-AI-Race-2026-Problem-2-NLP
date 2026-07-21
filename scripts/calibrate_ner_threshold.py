"""Select and record an NER confidence threshold from independent-dev reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json


def calibrate_threshold(
    model_dir: str | Path,
    evidence_paths: list[str | Path],
    *,
    report_path: str | Path,
) -> dict[str, Any]:
    if len(evidence_paths) < 2:
        raise ValueError("threshold calibration requires at least two evidence reports")
    model_root = Path(model_dir)
    metadata_path = model_root / "ner_metadata.json"
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError("NER metadata must be one JSON object")

    trials: list[dict[str, Any]] = []
    for raw_path in evidence_paths:
        path = Path(raw_path)
        evidence = read_json(path)
        if not isinstance(evidence, dict):
            raise ValueError(f"{path} must contain one report object")
        if evidence.get("purpose") != "phase3_independent_dev_ablation":
            raise ValueError(f"{path} is not an independent-dev ablation report")
        runtime = evidence.get("ner_runtime")
        modes = evidence.get("modes")
        if not isinstance(runtime, dict) or not isinstance(modes, dict):
            raise ValueError(f"{path} lacks runtime or mode evidence")
        model_result = modes.get("model")
        if not isinstance(model_result, dict):
            raise ValueError(f"{path} lacks model-only evaluation")
        evaluation = model_result.get("evaluation")
        aggregate = evaluation.get("aggregate") if isinstance(evaluation, dict) else None
        if not isinstance(aggregate, dict):
            raise ValueError(f"{path} lacks aggregate model-only metrics")
        threshold = float(runtime["minimum_span_confidence"])
        trials.append(
            {
                "threshold": threshold,
                "final_score": float(aggregate["final_score"]),
                "text_score": float(aggregate["text_score"]),
                "assertions_score": float(aggregate["assertions_score"]),
                "candidates_score": float(aggregate["candidates_score"]),
                "predicted_entities": int(aggregate["predicted_entities"]),
                "evidence_report": str(path).replace("\\", "/"),
            }
        )
    thresholds = [trial["threshold"] for trial in trials]
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("threshold evidence contains duplicate threshold values")
    selected = max(
        trials,
        key=lambda trial: (
            trial["final_score"],
            trial["text_score"],
            -trial["threshold"],
        ),
    )
    calibration = {
        "calibration_version": 1,
        "dataset_role": "independent_dev",
        "selection_mode": "model",
        "selection_metric": "local_final_score",
        "selected_threshold": selected["threshold"],
        "selected_metrics": selected,
        "trials": sorted(trials, key=lambda trial: trial["threshold"]),
        "manual_holdout_used": False,
        "public_test_used": False,
    }
    metadata["minimum_span_confidence"] = selected["threshold"]
    metadata["threshold_calibration"] = calibration
    write_json(metadata_path, metadata)
    report = {
        "report_version": 1,
        "model_dir": str(model_root).replace("\\", "/"),
        **calibration,
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--evidence-report", action="append", required=True)
    parser.add_argument("--report-path", required=True)
    args = parser.parse_args()
    try:
        report = calibrate_threshold(
            args.model_dir,
            args.evidence_report,
            report_path=args.report_path,
        )
    except Exception as exc:
        print(f"NER threshold calibration failed: {exc}", file=sys.stderr)
        return 1
    print(f"selected_threshold={report['selected_threshold']:.2f}")
    print(f"selected_final_score={report['selected_metrics']['final_score']:.6f}")
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
