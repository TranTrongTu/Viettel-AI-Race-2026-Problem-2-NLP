import tempfile
import unittest
from pathlib import Path

from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.evaluation.matching import match_entities
from clinical_concepts.evaluation.scorer import score_record
from clinical_concepts.evaluation.wer import text_similarity, word_error_rate
from clinical_concepts.io import write_json
from clinical_concepts.schema import ENTITY_TYPES, LAB_TEST
from scripts.evaluate_local import evaluate_directories


def entity(
    text,
    entity_type="TRIỆU_CHỨNG",
    position=None,
    assertions=None,
    candidates=None,
):
    return {
        "text": text,
        "type": entity_type,
        "position": position or [0, len(text)],
        "assertions": assertions or [],
        "candidates": candidates or [],
    }


class EvaluationMetricTest(unittest.TestCase):
    def test_word_error_rate_and_similarity(self):
        self.assertEqual(word_error_rate("ho đờm xanh", "ho đờm xanh"), 0.0)
        self.assertAlmostEqual(word_error_rate("ho đờm xanh", "ho đờm"), 1 / 3)
        self.assertAlmostEqual(text_similarity("ho đờm xanh", "ho đờm"), 2 / 3)

    def test_jaccard_handles_empty_and_partial_sets(self):
        self.assertEqual(jaccard_similarity([], []), 1.0)
        self.assertEqual(jaccard_similarity([], ["isNegated"]), 0.0)
        self.assertEqual(jaccard_similarity(["A", "B"], ["B", "C"]), 1 / 3)

    def test_matching_prefers_exact_position(self):
        gold = [entity("đau ngực", position=[10, 19])]
        predictions = [
            entity("đau", position=[10, 14]),
            entity("đau ngực", position=[10, 19]),
        ]

        matches = match_entities(gold, predictions)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].prediction_index, 1)
        self.assertTrue(matches[0].exact_position)

    def test_perfect_record_scores_one(self):
        gold = [
            entity(
                "hen suyễn",
                entity_type="CHẨN_ĐOÁN",
                assertions=["isHistorical"],
                candidates=["J45.9"],
            )
        ]

        score = score_record(gold, gold)

        self.assertEqual(score.text_score, 1.0)
        self.assertEqual(score.assertions_score, 1.0)
        self.assertEqual(score.candidates_score, 1.0)
        self.assertEqual(score.final_score, 1.0)

    def test_extra_prediction_is_penalized(self):
        gold = [entity("ho")]
        predictions = [entity("ho"), entity("sốt", position=[5, 8])]

        score = score_record(gold, predictions)

        self.assertEqual(score.text_score, 0.5)
        self.assertEqual(score.assertions_score, 0.5)

    def test_candidate_jaccard_uses_gold_size_weight(self):
        gold = [
            entity(
                "trào ngược",
                entity_type="CHẨN_ĐOÁN",
                candidates=["K21.0", "K21.9"],
            )
        ]
        prediction = [
            entity(
                "trào ngược",
                entity_type="CHẨN_ĐOÁN",
                candidates=["K21.9", "K22.0"],
            )
        ]

        score = score_record(gold, prediction)

        self.assertAlmostEqual(score.candidates_score, 1 / 3)
        self.assertEqual(score.candidates_weight, 3.0)

    def test_directory_evaluator_reports_all_four_scores(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            gold_dir = root / "gold"
            prediction_dir = root / "prediction"
            write_json(gold_dir / "1.json", [entity("ho")])
            write_json(prediction_dir / "1.json", [entity("ho")])

            report, warnings = evaluate_directories(gold_dir, prediction_dir)

            self.assertEqual(warnings, [])
            self.assertEqual(report["aggregate"]["text_score"], 1.0)
            self.assertEqual(report["aggregate"]["assertions_score"], 1.0)
            self.assertEqual(report["aggregate"]["candidates_score"], 1.0)
            self.assertEqual(report["aggregate"]["final_score"], 1.0)

    def test_all_assertion_scope_includes_lab_entities(self):
        gold = [
            entity(
                "CRP",
                entity_type=LAB_TEST,
                assertions=["isHistorical"],
            )
        ]
        prediction = [entity("CRP", entity_type=LAB_TEST, assertions=[])]

        legacy = score_record(gold, prediction)
        all_types = score_record(
            gold,
            prediction,
            assertion_entity_types=ENTITY_TYPES,
        )

        self.assertEqual(legacy.assertions_weight, 0.0)
        self.assertEqual(legacy.assertions_score, 1.0)
        self.assertEqual(all_types.assertions_weight, 1.0)
        self.assertEqual(all_types.assertions_score, 0.0)


if __name__ == "__main__":
    unittest.main()
