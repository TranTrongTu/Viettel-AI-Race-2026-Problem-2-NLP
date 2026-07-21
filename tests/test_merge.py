from __future__ import annotations

import unittest

from clinical_concepts.postprocessing.merge import resolve_exact_boundary_type_conflicts
from clinical_concepts.schema import InternalSpan


class HybridMergeTest(unittest.TestCase):
    def test_exact_boundary_type_conflict_prefers_verified_rule(self):
        spans = [
            InternalSpan(0, 3, "abc", "CHẨN_ĐOÁN", "rule", 0.7, {}),
            InternalSpan(
                0,
                3,
                "abc",
                "TRIỆU_CHỨNG",
                "transformer_ner",
                0.9,
                {},
            ),
            InternalSpan(5, 8, "xyz", "THUỐC", "rule", 0.8, {}),
        ]

        merged = resolve_exact_boundary_type_conflicts(spans)

        self.assertEqual(
            [(span.start, span.type) for span in merged],
            [(0, "CHẨN_ĐOÁN"), (5, "THUỐC")],
        )


if __name__ == "__main__":
    unittest.main()
