import tempfile
import unittest
from pathlib import Path

from clinical_concepts.io import write_json
from clinical_concepts.schema import IS_NEGATED, SYMPTOM
from scripts.evaluate_draft_extraction import exact_span_analysis


class DraftEvaluationTest(unittest.TestCase):
    def test_exact_span_analysis_reports_type_metrics_and_assertions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            gold = root / "gold"
            pred = root / "pred"
            gold.mkdir()
            pred.mkdir()
            entities = [
                {
                    "text": "ho",
                    "type": SYMPTOM,
                    "position": [0, 2],
                    "assertions": [IS_NEGATED],
                    "candidates": [],
                }
            ]
            write_json(gold / "0001.json", entities)
            write_json(pred / "0001.json", entities)

            report = exact_span_analysis(gold, pred)

            self.assertEqual(report["micro"]["f1"], 1.0)
            self.assertEqual(report["by_type"][SYMPTOM]["exact_matches"], 1)
            self.assertEqual(report["assertion_jaccard_on_exact_spans"], 1.0)


if __name__ == "__main__":
    unittest.main()
