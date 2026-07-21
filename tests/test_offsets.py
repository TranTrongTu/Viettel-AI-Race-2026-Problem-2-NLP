import unittest

from clinical_concepts.validator import validate_output_entities


class OffsetValidationTest(unittest.TestCase):
    def test_end_exclusive_span_is_valid(self):
        text = "Bệnh nhân ho đờm xanh."
        start = text.index("ho")
        end = start + len("ho đờm xanh")
        entities = [
            {
                "text": "ho đờm xanh",
                "type": "TRIỆU_CHỨNG",
                "position": [start, end],
                "assertions": [],
                "candidates": [],
            }
        ]

        self.assertEqual(validate_output_entities(entities, text), [])

    def test_span_text_mismatch_is_invalid(self):
        text = "Bệnh nhân ho đờm xanh."
        entities = [
            {
                "text": "ho đờm",
                "type": "TRIỆU_CHỨNG",
                "position": [text.index("ho"), text.index("ho") + len("ho đờm xanh")],
                "assertions": [],
                "candidates": [],
            }
        ]

        issues = validate_output_entities(entities, text)

        self.assertTrue(issues)
        self.assertIn("does not match", issues[0].message)


if __name__ == "__main__":
    unittest.main()

