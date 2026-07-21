from __future__ import annotations

import unittest

from clinical_concepts.postprocessing.ensemble import merge_supported_secondary_entities


def entity(text, entity_type, start, end, candidates=None):
    value = {
        "text": text,
        "type": entity_type,
        "position": [start, end],
        "assertions": [],
    }
    if candidates is not None:
        value["candidates"] = candidates
    return value


class PredictionEnsembleTest(unittest.TestCase):
    def test_adds_only_candidate_supported_non_overlapping_type(self):
        primary = [entity("abc", "CHẨN_ĐOÁN", 0, 3, ["A00"])]
        secondary = [
            entity("abc", "CHẨN_ĐOÁN", 0, 3, ["A00"]),
            entity("bc", "CHẨN_ĐOÁN", 1, 3, ["A01"]),
            entity("def", "CHẨN_ĐOÁN", 4, 7, []),
            entity("ghi", "TRIỆU_CHỨNG", 8, 11),
            entity("jkl", "CHẨN_ĐOÁN", 12, 15, ["A02"]),
        ]

        merged = merge_supported_secondary_entities(
            primary,
            secondary,
            add_types={"CHẨN_ĐOÁN"},
        )

        self.assertEqual(
            [(item["text"], item["position"]) for item in merged],
            [("abc", [0, 3]), ("jkl", [12, 15])],
        )


if __name__ == "__main__":
    unittest.main()
