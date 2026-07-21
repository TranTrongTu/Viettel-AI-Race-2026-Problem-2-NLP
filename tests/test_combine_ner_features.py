from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.combine_transformer_ner_features import combine_features


def _feature(document_id: str, role: str) -> dict[str, object]:
    return {
        "document_id": document_id,
        "dataset_role": role,
        "window_index": 0,
        "input_ids": [101, 102],
        "attention_mask": [1, 1],
        "token_type_ids": None,
        "offset_mapping": [[0, 0], [0, 0]],
        "labels": [-100, -100],
        "owner_entity_indices": [],
    }


class CombineNerFeaturesTest(unittest.TestCase):
    def test_combines_synthetic_features_and_prefixes_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sources = [root / "a.jsonl", root / "b.jsonl"]
            for source in sources:
                source.write_text(
                    json.dumps(_feature("0001", "synthetic_train")) + "\n",
                    encoding="utf-8",
                )
            output = root / "combined.jsonl"
            report = combine_features(
                sources,
                output,
                report_path=root / "report.json",
            )

            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual([item["document_id"] for item in records], ["s1_0001", "s2_0001"])
            self.assertEqual(report["feature_count"], 2)

    def test_rejects_independent_dev_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            sources = [root / "a.jsonl", root / "b.jsonl"]
            sources[0].write_text(
                json.dumps(_feature("1", "synthetic_train")) + "\n",
                encoding="utf-8",
            )
            sources[1].write_text(
                json.dumps(_feature("2", "independent_dev")) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "forbidden dataset_role"):
                combine_features(
                    sources,
                    root / "combined.jsonl",
                    report_path=root / "report.json",
                )


if __name__ == "__main__":
    unittest.main()
