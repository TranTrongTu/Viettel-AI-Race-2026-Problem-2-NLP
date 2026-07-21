import unittest

from clinical_concepts.ner import (
    AlignmentError,
    align_entities_to_tags,
    build_sliding_windows,
    tokenize_with_offsets,
    validate_entity_window_coverage,
    validate_tag_round_trip,
    validate_token_window_coverage,
)
from clinical_concepts.schema import MEDICATION, SYMPTOM


def make_entity(text, mention, entity_type, *, start=None):
    entity_start = text.index(mention) if start is None else start
    return {
        "text": mention,
        "type": entity_type,
        "position": [entity_start, entity_start + len(mention)],
        "assertions": [],
        "candidates": [],
    }


class NerAlignmentTest(unittest.TestCase):
    def test_bilou_alignment_round_trips_vietnamese_spans(self):
        text = "Không ho. Dùng amlodipine 10 mg."
        entities = [
            make_entity(text, "ho", SYMPTOM),
            make_entity(text, "amlodipine 10 mg", MEDICATION),
        ]
        tokenized = tokenize_with_offsets(text)

        tags = align_entities_to_tags(text, entities, tokenized.offsets, scheme="BILOU")

        self.assertEqual(tags[tokenized.tokens.index("ho")], f"U-{SYMPTOM}")
        medication_start = tokenized.tokens.index("amlodipine")
        self.assertEqual(
            tags[medication_start : medication_start + 3],
            [f"B-{MEDICATION}", f"I-{MEDICATION}", f"L-{MEDICATION}"],
        )
        validate_tag_round_trip(
            text, entities, tokenized.offsets, tags, scheme="BILOU"
        )

    def test_bio_alignment_uses_b_for_single_token(self):
        text = "Bệnh nhân ho."
        entity = make_entity(text, "ho", SYMPTOM)
        tokenized = tokenize_with_offsets(text)

        tags = align_entities_to_tags(text, [entity], tokenized.offsets, scheme="BIO")

        self.assertEqual(tags[tokenized.tokens.index("ho")], f"B-{SYMPTOM}")
        validate_tag_round_trip(text, [entity], tokenized.offsets, tags, scheme="BIO")

    def test_special_token_offsets_receive_null_labels(self):
        text = "ho"
        entity = make_entity(text, "ho", SYMPTOM)
        offsets = [(0, 0), (0, 2), (0, 0)]

        tags = align_entities_to_tags(text, [entity], offsets, scheme="BILOU")

        self.assertEqual(tags, [None, f"U-{SYMPTOM}", None])
        validate_tag_round_trip(text, [entity], offsets, tags, scheme="BILOU")

    def test_overlap_is_rejected(self):
        text = "đau ngực"
        entities = [
            make_entity(text, "đau ngực", SYMPTOM),
            make_entity(text, "ngực", SYMPTOM),
        ]
        tokenized = tokenize_with_offsets(text)

        with self.assertRaisesRegex(AlignmentError, "overlapping entities"):
            align_entities_to_tags(text, entities, tokenized.offsets)

    def test_truncated_entity_is_rejected(self):
        text = "amlodipine 10 mg"
        entity = make_entity(text, text, MEDICATION)
        tokenized = tokenize_with_offsets(text)

        with self.assertRaisesRegex(AlignmentError, "not fully covered"):
            align_entities_to_tags(text, [entity], tokenized.offsets[:2])

    def test_entity_cutting_through_token_is_rejected(self):
        text = "không ho"
        entity = make_entity(text, "ho", SYMPTOM)

        with self.assertRaisesRegex(AlignmentError, "token boundaries"):
            align_entities_to_tags(text, [entity], [(0, len(text))])


class SlidingWindowTest(unittest.TestCase):
    def test_windows_cover_tokens_and_restore_global_character_ranges(self):
        text = " ".join(f"t{i}" for i in range(9))
        tokenized = tokenize_with_offsets(text)

        windows = build_sliding_windows(
            tokenized.offsets, max_tokens=4, overlap_tokens=2
        )

        self.assertEqual(
            [(window.token_start, window.token_end) for window in windows],
            [(0, 4), (2, 6), (4, 8), (5, 9)],
        )
        self.assertEqual(windows[-1].char_end, len(text))
        validate_token_window_coverage(len(tokenized.tokens), windows)

    def test_entity_crossing_every_window_boundary_is_rejected(self):
        text = " ".join(f"t{i}" for i in range(9))
        tokenized = tokenize_with_offsets(text)
        windows = build_sliding_windows(
            tokenized.offsets, max_tokens=4, overlap_tokens=2
        )
        start = tokenized.offsets[3][0]
        end = tokenized.offsets[6][1]
        entity = {
            "text": text[start:end],
            "type": SYMPTOM,
            "position": [start, end],
        }

        with self.assertRaisesRegex(AlignmentError, "crosses every"):
            validate_entity_window_coverage([entity], windows)


if __name__ == "__main__":
    unittest.main()
