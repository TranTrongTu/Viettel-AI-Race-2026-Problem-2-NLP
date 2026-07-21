from __future__ import annotations

import unittest

from scripts.evaluate_ner_ablation import ensure_independent_dev_path


class NerAblationTest(unittest.TestCase):
    def test_accepts_independent_dev(self):
        ensure_independent_dev_path("data/dev/input")

    def test_rejects_protected_evaluation_sets(self):
        for path in (
            "data/public_audit/input",
            "data/shadow_private/input",
            "data/shadow_compromised_v1/input",
            "data/manual_holdout_v1/input",
            "data/manual_holdout_review_v1/input",
        ):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    ensure_independent_dev_path(path)


if __name__ == "__main__":
    unittest.main()
