from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clinical_concepts.io import read_json, write_json
from scripts.calibrate_ner_threshold import calibrate_threshold


def _report(threshold: float, score: float) -> dict[str, object]:
    return {
        "purpose": "phase3_independent_dev_ablation",
        "ner_runtime": {"minimum_span_confidence": threshold},
        "modes": {
            "model": {
                "evaluation": {
                    "aggregate": {
                        "final_score": score,
                        "text_score": score,
                        "assertions_score": score,
                        "candidates_score": score,
                        "predicted_entities": 2,
                    }
                }
            }
        },
    }


class NerThresholdCalibrationTest(unittest.TestCase):
    def test_selects_best_independent_dev_threshold_and_updates_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_dir = root / "model"
            model_dir.mkdir()
            write_json(model_dir / "ner_metadata.json", {"minimum_span_confidence": 0.55})
            evidence = []
            for index, (threshold, score) in enumerate(((0.5, 0.7), (0.6, 0.8))):
                path = root / f"report-{index}.json"
                write_json(path, _report(threshold, score))
                evidence.append(path)

            report = calibrate_threshold(
                model_dir,
                evidence,
                report_path=root / "calibration.json",
            )

            metadata = read_json(model_dir / "ner_metadata.json")
            self.assertEqual(report["selected_threshold"], 0.6)
            self.assertEqual(metadata["minimum_span_confidence"], 0.6)
            self.assertFalse(report["manual_holdout_used"])

    def test_rejects_non_ablation_evidence(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_dir = root / "model"
            model_dir.mkdir()
            write_json(model_dir / "ner_metadata.json", {})
            paths = []
            for index in range(2):
                path = root / f"report-{index}.json"
                value = _report(0.5 + index / 10, 0.7)
                value["purpose"] = "manual_holdout"
                write_json(path, value)
                paths.append(path)
            with self.assertRaisesRegex(ValueError, "independent-dev"):
                calibrate_threshold(model_dir, paths, report_path=root / "out.json")


if __name__ == "__main__":
    unittest.main()
