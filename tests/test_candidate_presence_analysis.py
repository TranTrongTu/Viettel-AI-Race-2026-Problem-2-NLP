from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.schema import DIAGNOSIS
from scripts.analyze_candidate_presence import analyze_candidate_presence


class CandidatePresenceAnalysisTest(unittest.TestCase):
    def test_reports_precision_gain_and_exact_match_loss(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            gold = root / "gold"
            pred = root / "pred"
            gold.mkdir()
            pred.mkdir()
            entity = {
                "text": "diagnosis",
                "type": DIAGNOSIS,
                "position": [0, 9],
                "assertions": [],
                "candidates": ["A00"],
            }
            (gold / "1.json").write_text(json.dumps([entity]), encoding="utf-8")
            predictions = [
                {**entity, "candidates": []},
                {
                    "text": "extra",
                    "type": DIAGNOSIS,
                    "position": [10, 15],
                    "assertions": [],
                    "candidates": ["B00"],
                },
            ]
            (pred / "1.json").write_text(json.dumps(predictions), encoding="utf-8")

            report = analyze_candidate_presence(gold, pred)
            values = report["by_type"][DIAGNOSIS]
            self.assertEqual(values["matched_without_candidates"], 1)
            self.assertEqual(values["require_candidate"]["predicted"], 1)
            self.assertEqual(values["require_candidate"]["exact_matches"], 0)


if __name__ == "__main__":
    unittest.main()
