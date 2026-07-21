from __future__ import annotations

import unittest

from scripts.generate_assertion_scope_data import build_scope_document


class AssertionScopeDataTest(unittest.TestCase):
    def test_document_covers_all_multi_label_combinations_with_exact_offsets(self):
        diagnoses = [f"bệnh mẫu {index}" for index in range(7)]
        text, entities = build_scope_document(
            ["đau đầu", "sốt"],
            diagnoses,
            "thuốc mẫu 10 mg",
            variant_index=0,
        )

        combinations = {tuple(sorted(entity["assertions"])) for entity in entities}
        self.assertIn((), combinations)
        self.assertIn(("isNegated",), combinations)
        self.assertIn(("isFamily", "isHistorical"), combinations)
        self.assertIn(("isHistorical", "isNegated"), combinations)
        self.assertIn(("isFamily", "isNegated"), combinations)
        self.assertIn(("isFamily", "isHistorical", "isNegated"), combinations)
        for entity in entities:
            start, end = entity["position"]
            self.assertEqual(text[start:end], entity["text"])


if __name__ == "__main__":
    unittest.main()
