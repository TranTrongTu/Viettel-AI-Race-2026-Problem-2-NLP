import unittest

from scripts.build_annotation_set import build_document_labels, validate_dataset_provenance


class AnnotationSetBuilderTest(unittest.TestCase):
    def test_selects_one_occurrence_and_preserves_original_offset(self):
        text = "Tiền sử ho. Hiện tại ho nhiều."
        specs = [
            {
                "text": "ho",
                "type": "TRIỆU_CHỨNG",
                "expected_count": 2,
                "occurrences": [2],
            }
        ]

        entities = build_document_labels(text, specs, "sample.txt")

        self.assertEqual(len(entities), 1)
        self.assertEqual(entities[0]["text"], "ho")
        self.assertEqual(entities[0]["position"], [21, 23])
        self.assertEqual(text[21:23], "ho")

    def test_rejects_unexpected_phrase_count(self):
        specs = [
            {
                "text": "ho",
                "type": "TRIỆU_CHỨNG",
                "expected_count": 2,
            }
        ]

        with self.assertRaisesRegex(ValueError, "expected 2 matches"):
            build_document_labels("Bệnh nhân ho.", specs, "sample.txt")

    def test_rejects_public_test_provenance_for_independent_dev(self):
        manifest = {
            "dataset_role": "independent_dev",
            "source_provenance": "organizer_public_test",
        }

        with self.assertRaisesRegex(ValueError, "only be built as public_audit"):
            validate_dataset_provenance(manifest)


if __name__ == "__main__":
    unittest.main()
