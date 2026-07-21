from __future__ import annotations

import unittest

from clinical_concepts.ner.training import (
    TokenClassificationCollator,
    _exact_metrics,
    build_entity_type_class_weights,
    load_features,
)
from clinical_concepts.ner.transformer_data import build_label_maps


class FakePadTokenizer:
    padding_side = "right"

    def pad(self, items, padding, return_tensors):
        import torch

        self.assertions = (padding, return_tensors)
        maximum = max(len(item["input_ids"]) for item in items)
        return {
            "input_ids": torch.tensor(
                [item["input_ids"] + [0] * (maximum - len(item["input_ids"])) for item in items]
            ),
            "attention_mask": torch.tensor(
                [
                    item["attention_mask"]
                    + [0] * (maximum - len(item["attention_mask"]))
                    for item in items
                ]
            ),
        }


class NerTrainingTest(unittest.TestCase):
    def test_collator_right_pads_labels_with_ignore_index(self):
        collator = TokenClassificationCollator(FakePadTokenizer())
        batch = collator(
            [
                {
                    "input_ids": [1, 2],
                    "attention_mask": [1, 1],
                    "labels": [-100, 1],
                    "token_type_ids": None,
                },
                {
                    "input_ids": [1, 2, 3],
                    "attention_mask": [1, 1, 1],
                    "labels": [-100, 0, 2],
                    "token_type_ids": None,
                },
            ]
        )

        self.assertEqual(batch["labels"].tolist(), [[-100, 1, -100], [-100, 0, 2]])

    def test_exact_span_metrics_count_type_and_offsets(self):
        predicted = {("1", 0, 2, "A"), ("1", 5, 8, "B")}
        gold = {("1", 0, 2, "A"), ("1", 5, 8, "A")}

        metrics = _exact_metrics(predicted, gold)

        self.assertEqual(metrics.true_positive, 1)
        self.assertEqual(metrics.precision, 0.5)
        self.assertEqual(metrics.recall, 0.5)
        self.assertEqual(metrics.f1, 0.5)

    def test_training_rejects_manual_holdout_path_before_reading(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            load_features(
                "data/manual_holdout_v1/features.jsonl",
                allowed_dataset_roles=frozenset({"synthetic_train"}),
            )

    def test_class_weights_use_type_counts_instead_of_rare_bilou_prefixes(self):
        label2id, id2label = build_label_maps()
        symptom_ids = [label2id[f"{prefix}-TRIỆU_CHỨNG"] for prefix in "BILU"]
        medication_ids = [label2id[f"{prefix}-THUỐC"] for prefix in "BILU"]
        features = [
            {
                "labels": (
                    [label2id["O"]] * 20
                    + symptom_ids * 5
                    + medication_ids
                    + [-100]
                )
            }
        ]

        weights, statistics = build_entity_type_class_weights(
            features,
            id2label=id2label,
            outside_weight=0.5,
            minimum_entity_weight=0.75,
            maximum_entity_weight=2.5,
        )

        self.assertEqual(weights[label2id["O"]], 0.5)
        self.assertEqual(
            {weights[label_id] for label_id in symptom_ids},
            {weights[symptom_ids[0]]},
        )
        self.assertEqual(
            {weights[label_id] for label_id in medication_ids},
            {weights[medication_ids[0]]},
        )
        self.assertGreater(weights[medication_ids[0]], weights[symptom_ids[0]])
        self.assertEqual(statistics["source"], "train_features_only")
        self.assertEqual(statistics["active_token_count"], 44)


if __name__ == "__main__":
    unittest.main()
