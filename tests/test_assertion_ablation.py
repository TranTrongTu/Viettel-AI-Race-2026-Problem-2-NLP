import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.assertions.classifier import AssertionPrediction
from clinical_concepts.schema import DIAGNOSIS
from scripts.evaluate_assertion_ablation import evaluate_assertion_ablation


class FakeClassifier:
    def predict(self, text, spans):
        return {
            (span.start, span.end, span.type): AssertionPrediction(
                assertions=("isFamily",),
                probabilities={
                    "isNegated": 0.1,
                    "isFamily": 0.9,
                    "isHistorical": 0.1,
                },
            )
            for span in spans
        }


class AssertionAblationTest(unittest.TestCase):
    def test_evaluates_rule_model_and_hybrid_without_gold_metadata(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            labels_dir = root / "labels"
            input_dir.mkdir()
            labels_dir.mkdir()
            text = "Không ghi nhận viêm phổi."
            start = text.index("viêm phổi")
            (input_dir / "0001.txt").write_text(text, encoding="utf-8")
            (labels_dir / "0001.json").write_text(
                json.dumps(
                    [
                        {
                            "text": "viêm phổi",
                            "type": DIAGNOSIS,
                            "candidates": [],
                            "assertions": ["isNegated"],
                            "position": [start, start + len("viêm phổi")],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            report = evaluate_assertion_ablation(input_dir, labels_dir, FakeClassifier())

            self.assertEqual(report["modes"]["rule"]["mean_jaccard"], 1.0)
            self.assertEqual(report["modes"]["model"]["mean_jaccard"], 0.0)
            self.assertEqual(report["modes"]["hybrid_union"]["mean_jaccard"], 0.5)
            self.assertEqual(report["modes"]["hybrid"]["mean_jaccard"], 1.0)


if __name__ == "__main__":
    unittest.main()
