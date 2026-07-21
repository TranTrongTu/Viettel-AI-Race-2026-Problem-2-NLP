from __future__ import annotations

import unittest

from clinical_concepts.ner.transformer_data import (
    build_document_features,
    build_label_maps,
    expand_entities_to_token_boundaries,
)
from clinical_concepts.schema import SYMPTOM


class FakeFastTokenizer:
    is_fast = True
    name_or_path = "fake-fast-tokenizer"

    def __call__(self, text, **kwargs):
        del text, kwargs
        return {
            "input_ids": [[101, 10, 11, 12, 102], [101, 11, 12, 13, 102]],
            "attention_mask": [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
            "offset_mapping": [
                [(0, 0), (0, 2), (3, 6), (7, 10), (0, 0)],
                [(0, 0), (3, 6), (7, 10), (11, 15), (0, 0)],
            ],
            "special_tokens_mask": [[1, 0, 0, 0, 1], [1, 0, 0, 0, 1]],
        }


class TransformerNerDataTest(unittest.TestCase):
    def test_overlap_assigns_one_owner_and_masks_non_owner_tokens(self):
        text = "ho sốt đau ngực"
        record = {
            "document_id": "0001",
            "dataset_role": "synthetic_train",
            "text": text,
            "entities": [
                {
                    "text": "sốt",
                    "type": SYMPTOM,
                    "position": [3, 6],
                },
                {
                    "text": "đau ngực",
                    "type": SYMPTOM,
                    "position": [7, 15],
                },
            ],
        }

        features = build_document_features(
            record,
            FakeFastTokenizer(),
            max_length=8,
            stride=2,
        )

        label2id, _ = build_label_maps()
        self.assertEqual(features[0].owner_entity_indices, (0,))
        self.assertEqual(features[1].owner_entity_indices, (1,))
        self.assertEqual(features[0].labels[2], label2id[f"U-{SYMPTOM}"])
        self.assertEqual(features[1].labels[1], -100)
        self.assertEqual(features[1].labels[2], label2id[f"B-{SYMPTOM}"])
        self.assertEqual(features[1].labels[3], label2id[f"L-{SYMPTOM}"])

    def test_rejects_non_fast_tokenizer(self):
        tokenizer = FakeFastTokenizer()
        tokenizer.is_fast = False
        with self.assertRaisesRegex(ValueError, "fast tokenizer"):
            build_document_features(
                {
                    "document_id": "x",
                    "dataset_role": "synthetic_train",
                    "text": "ho",
                    "entities": [],
                },
                tokenizer,
                max_length=8,
                stride=2,
            )

    def test_expands_noisy_partial_word_span_to_model_token(self):
        text = "Không sốt"
        entities = [
            {
                "text": "hông sốt",
                "type": SYMPTOM,
                "position": [1, 9],
            }
        ]

        repaired, repair_count, duplicate_count = expand_entities_to_token_boundaries(
            text,
            entities,
            [(0, 5), (6, 9)],
        )

        self.assertEqual(repair_count, 1)
        self.assertEqual(duplicate_count, 0)
        self.assertEqual(repaired[0]["text"], "Không sốt")
        self.assertEqual(repaired[0]["position"], [0, 9])


if __name__ == "__main__":
    unittest.main()
