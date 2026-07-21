from __future__ import annotations

import unittest

from clinical_concepts.ner.model_extractor import (
    ModelSpan,
    decode_model_window,
    filter_model_spans_by_confidence,
    filter_model_spans_by_structure,
    merge_model_windows,
    parse_confidence_thresholds,
    parse_entity_types,
    parse_maximum_characters,
)
from clinical_concepts.schema import DIAGNOSIS, SYMPTOM


class ModelNerDecoderTest(unittest.TestCase):
    def test_decodes_valid_bilou_with_exact_global_offsets(self):
        spans = decode_model_window(
            [(0, 0), (10, 13), (14, 18), (0, 0)],
            [None, f"B-{SYMPTOM}", f"L-{SYMPTOM}", None],
            [1.0, 0.8, 0.9, 1.0],
        )

        self.assertEqual(len(spans), 1)
        self.assertEqual((spans[0].start, spans[0].end), (10, 18))
        self.assertAlmostEqual(spans[0].confidence, 0.85)

    def test_repairs_invalid_i_and_l_transitions(self):
        spans = decode_model_window(
            [(0, 2), (3, 6)],
            [f"I-{SYMPTOM}", f"L-{DIAGNOSIS}"],
            [0.9, 0.8],
        )

        self.assertEqual(
            [(span.start, span.end, span.type) for span in spans],
            [(0, 2, SYMPTOM), (3, 6, DIAGNOSIS)],
        )

    def test_window_merge_keeps_highest_confidence_overlap(self):
        merged = merge_model_windows(
            [
                ModelSpan(5, 10, SYMPTOM, 0.7),
                ModelSpan(5, 12, DIAGNOSIS, 0.9),
                ModelSpan(20, 25, SYMPTOM, 0.8),
            ]
        )

        self.assertEqual(
            [(span.start, span.end, span.type) for span in merged],
            [(5, 12, DIAGNOSIS), (20, 25, SYMPTOM)],
        )

    def test_type_specific_confidence_filter(self):
        filtered = filter_model_spans_by_confidence(
            [
                ModelSpan(0, 4, DIAGNOSIS, 0.9),
                ModelSpan(5, 9, SYMPTOM, 0.7),
            ],
            minimum_confidence=0.6,
            minimum_confidence_by_type={DIAGNOSIS: 0.95},
        )

        self.assertEqual(filtered, [ModelSpan(5, 9, SYMPTOM, 0.7)])

    def test_type_specific_confidence_filter_rejects_unknown_type(self):
        with self.assertRaisesRegex(ValueError, "unknown NER threshold"):
            filter_model_spans_by_confidence(
                [],
                minimum_confidence=0.6,
                minimum_confidence_by_type={"UNKNOWN": 0.9},
            )

    def test_parses_ascii_type_threshold_aliases(self):
        self.assertEqual(
            parse_confidence_thresholds("diagnosis=0.95,symptom=0.8"),
            {DIAGNOSIS: 0.95, SYMPTOM: 0.8},
        )

    def test_structure_filter_applies_type_length_gate(self):
        filtered = filter_model_spans_by_structure(
            [
                ModelSpan(0, 60, DIAGNOSIS, 0.95),
                ModelSpan(61, 70, SYMPTOM, 0.7),
            ],
            maximum_characters_by_type={DIAGNOSIS: 50},
        )
        self.assertEqual(filtered, [ModelSpan(61, 70, SYMPTOM, 0.7)])

    def test_parses_ascii_maximum_character_aliases(self):
        self.assertEqual(
            parse_maximum_characters("diagnosis=50"),
            {DIAGNOSIS: 50},
        )

    def test_parses_entity_type_aliases(self):
        self.assertEqual(
            parse_entity_types("diagnosis,medication"),
            (DIAGNOSIS, "THUỐC"),
        )


if __name__ == "__main__":
    unittest.main()
