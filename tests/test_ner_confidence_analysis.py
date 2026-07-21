from __future__ import annotations

import unittest

from scripts.analyze_ner_confidence import confidence_summary, threshold_metrics


class NerConfidenceAnalysisTest(unittest.TestCase):
    def test_confidence_summary_interpolates_quartiles(self):
        summary = confidence_summary([0.1, 0.3, 0.5, 0.9])
        self.assertEqual(summary["count"], 4)
        self.assertAlmostEqual(summary["median"], 0.4)
        self.assertEqual(summary["maximum"], 0.9)

    def test_threshold_metrics_are_precision_oriented(self):
        trials = threshold_metrics(
            [(0.95, True), (0.9, False), (0.7, True)],
            gold_count=4,
            thresholds=[0.0, 0.92],
        )
        self.assertEqual(trials[0]["predicted"], 3)
        self.assertEqual(trials[0]["true_positive"], 2)
        self.assertEqual(trials[1]["predicted"], 1)
        self.assertEqual(trials[1]["precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
