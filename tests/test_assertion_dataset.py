from __future__ import annotations

import unittest

from clinical_concepts.assertions.dataset import (
    ENTITY_END_MARKER,
    ENTITY_START_MARKER,
    build_document_samples,
    iter_assertion_samples,
    render_entity_context,
)
from clinical_concepts.schema import DIAGNOSIS, IS_FAMILY, IS_HISTORICAL, IS_NEGATED


class AssertionDatasetTest(unittest.TestCase):
    def test_context_marks_exact_repeated_entity_occurrence(self):
        text = "Hen ổn định. Mẹ từng mắc hen từ nhỏ."
        start = text.rindex("hen")
        context = render_entity_context(text, start, start + 3, DIAGNOSIS)

        self.assertIn(f"{ENTITY_START_MARKER} hen {ENTITY_END_MARKER}", context)
        self.assertEqual(context.count(ENTITY_START_MARKER), 1)

    def test_builds_multi_label_vector_in_stable_order(self):
        text = "Mẹ trước đây không mắc hen."
        start = text.index("hen")
        entities = [
            {
                "text": "hen",
                "type": DIAGNOSIS,
                "position": [start, start + 3],
                "assertions": [IS_HISTORICAL, IS_NEGATED, IS_FAMILY],
                "candidates": [],
            }
        ]

        samples = build_document_samples(
            "1",
            text,
            entities,
            dataset_role="synthetic_train",
            source_id="scope",
        )

        self.assertEqual(samples[0].assertions, (IS_NEGATED, IS_FAMILY, IS_HISTORICAL))
        self.assertEqual(samples[0].labels, (1, 1, 1))

    def test_refuses_protected_artifact_path(self):
        with self.assertRaisesRegex(ValueError, "protected"):
            list(iter_assertion_samples("data/manual_holdout_v1/assertions.jsonl"))


if __name__ == "__main__":
    unittest.main()
