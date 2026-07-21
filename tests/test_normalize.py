import unittest

from clinical_concepts.normalize import normalize_for_matching


class NormalizeForMatchingTest(unittest.TestCase):
    def test_split_uses_independent_lexicon_and_maps_each_part_back(self):
        text = "Bệnh nhân dùng metformintrong ngày."
        normalized = normalize_for_matching(
            text,
            split_lexicon={"metformin", "trong"},
        )

        self.assertIn("metformin trong", normalized.normalized)
        start = normalized.normalized.index("trong")
        end = start + len("trong")

        original_start, original_end = normalized.original_span(start, end)

        self.assertEqual(text[original_start:original_end], "trong")

    def test_collapse_generic_compact_repetition_and_map_back(self):
        text = "Bệnh nhân sốtsốt về đêm."
        normalized = normalize_for_matching(text)

        self.assertIn("sốt về đêm", normalized.normalized)
        start = normalized.normalized.index("sốt")
        end = start + len("sốt")

        original_start, original_end = normalized.original_span(start, end)

        self.assertEqual(text[original_start:original_end], "sốt")

    def test_joined_token_is_unchanged_without_independent_lexicon(self):
        text = "Bệnh nhân dùng metformintrong ngày."

        normalized = normalize_for_matching(text)

        self.assertEqual(normalized.normalized, text)


if __name__ == "__main__":
    unittest.main()
