from __future__ import annotations

import unittest

from clinical_concepts.ner.gliner_extractor import GlinerNerExtractor
from clinical_concepts.schema import DIAGNOSIS, SYMPTOM


class FakeGliner:
    def predict_entities(self, text, labels, **kwargs):
        entities = []
        for phrase, label, score in (
            ("đau ngực", "symptom", 0.8),
            ("viêm phổi", "disease", 0.7),
        ):
            start = text.find(phrase)
            if start >= 0:
                entities.append(
                    {
                        "text": phrase,
                        "label": label,
                        "score": score,
                        "start": start,
                        "end": start + len(phrase),
                    }
                )
        return entities


class GlinerExtractorTest(unittest.TestCase):
    def test_sliding_windows_restore_offsets_and_deduplicate_overlap(self):
        text = "một hai đau ngực bốn năm sáu viêm phổi tám chín"
        extractor = GlinerNerExtractor(
            "unused",
            model=FakeGliner(),
            minimum_confidence=0.5,
            maximum_words=6,
            overlap_words=3,
        )

        spans = extractor.extract(text)

        self.assertEqual(
            [(span.text, span.type, span.start, span.end) for span in spans],
            [
                ("đau ngực", SYMPTOM, text.index("đau ngực"), text.index("đau ngực") + 8),
                ("viêm phổi", DIAGNOSIS, text.index("viêm phổi"), text.index("viêm phổi") + 9),
            ],
        )

    def test_type_specific_threshold_filters_prediction(self):
        extractor = GlinerNerExtractor(
            "unused",
            model=FakeGliner(),
            minimum_confidence=0.5,
            minimum_confidence_by_type={DIAGNOSIS: 0.75},
        )

        spans = extractor.extract("đau ngực và viêm phổi")

        self.assertEqual([(span.text, span.type) for span in spans], [("đau ngực", SYMPTOM)])


if __name__ == "__main__":
    unittest.main()
