import tempfile
import unittest
from pathlib import Path

from clinical_concepts.assertions.classifier import (
    calibrate_assertion_thresholds,
    evaluate_assertion_probabilities,
    load_assertion_samples,
    stratified_sample,
)


class AssertionClassifierTest(unittest.TestCase):
    def test_metrics_treat_empty_empty_as_perfect_jaccard(self):
        metrics = evaluate_assertion_probabilities(
            [[0.1, 0.1, 0.1], [0.9, 0.1, 0.8]],
            [[0, 0, 0], [1, 0, 1]],
            [0.5, 0.5, 0.5],
        )

        self.assertEqual(metrics["mean_jaccard"], 1.0)
        self.assertEqual(metrics["exact_set_accuracy"], 1.0)
        self.assertEqual(metrics["micro_f1"], 1.0)

    def test_calibration_selects_per_label_thresholds(self):
        thresholds, metrics = calibrate_assertion_thresholds(
            [[0.4, 0.8, 0.2], [0.2, 0.4, 0.7], [0.2, 0.1, 0.2]],
            [[1, 1, 0], [0, 0, 1], [0, 0, 0]],
            grid=[0.25, 0.5, 0.75],
        )

        self.assertEqual(thresholds, (0.25, 0.5, 0.5))
        self.assertEqual(metrics["mean_jaccard"], 1.0)

    def test_stratified_cap_keeps_rare_combinations(self):
        samples = [
            {"sample_id": f"empty-{index}", "labels": [0, 0, 0]}
            for index in range(20)
        ]
        samples.extend(
            [
                {"sample_id": "negated", "labels": [1, 0, 0]},
                {"sample_id": "family", "labels": [0, 1, 0]},
                {"sample_id": "all", "labels": [1, 1, 1]},
            ]
        )

        selected = stratified_sample(samples, maximum=4, seed=7)

        self.assertEqual({tuple(item["labels"]) for item in selected}, {
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 1),
        })

    def test_loader_rejects_protected_holdout_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "manual_holdout_v1" / "samples.jsonl"
            path.parent.mkdir()
            path.write_text("", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "protected"):
                load_assertion_samples(
                    path,
                    allowed_dataset_roles=frozenset({"synthetic_train"}),
                )


if __name__ == "__main__":
    unittest.main()
