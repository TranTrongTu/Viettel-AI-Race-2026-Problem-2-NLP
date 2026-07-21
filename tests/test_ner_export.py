import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.schema import SYMPTOM
from scripts.export_ner_dataset import export_ner_dataset


class NerExportTest(unittest.TestCase):
    def test_export_writes_validated_jsonl_and_report(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "independent_dev"
            input_dir = root / "input"
            labels_dir = root / "labels"
            input_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            text = "Bệnh nhân không ho."
            start = text.index("ho")
            (input_dir / "0001.txt").write_text(text, encoding="utf-8")
            (labels_dir / "0001.json").write_text(
                json.dumps(
                    [
                        {
                            "text": "ho",
                            "type": SYMPTOM,
                            "position": [start, start + 2],
                            "assertions": ["isNegated"],
                            "candidates": [],
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (root / "dataset_metadata.json").write_text(
                json.dumps(
                    {
                        "dataset_role": "independent_dev",
                        "source_provenance": "unit_test_manual_fixture",
                    }
                ),
                encoding="utf-8",
            )
            output_path = Path(temp_dir) / "ner.jsonl"
            report_path = Path(temp_dir) / "ner_report.json"

            report = export_ner_dataset(
                input_dir,
                labels_dir,
                output_path,
                dataset_role="independent_dev",
                report_path=report_path,
                max_tokens=8,
                overlap_tokens=2,
            )

            record = json.loads(output_path.read_text(encoding="utf-8").strip())
            self.assertEqual(report["document_count"], 1)
            self.assertTrue(report["offset_round_trip_valid"])
            self.assertEqual(record["document_id"], "0001")
            self.assertEqual(record["text"], text)
            self.assertIn(f"U-{SYMPTOM}", record["tags"])
            self.assertTrue(report_path.exists())

    def test_export_refuses_public_or_shadow_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "public_audit"
            with self.assertRaisesRegex(ValueError, "protected public/shadow"):
                export_ner_dataset(
                    root / "input",
                    root / "labels",
                    Path(temp_dir) / "out.jsonl",
                    dataset_role="independent_dev",
                )

    def test_export_refuses_final_holdout_even_with_official_role(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "final_holdout"
            with self.assertRaisesRegex(ValueError, "protected public/shadow"):
                export_ner_dataset(
                    root / "input",
                    root / "labels",
                    Path(temp_dir) / "out.jsonl",
                    dataset_role="official_dev",
                )

    def test_optional_boundary_whitespace_trim_preserves_source_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "official_dev"
            input_dir = root / "input"
            labels_dir = root / "labels"
            input_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            text = "Bệnh nhân đau nhiều."
            start = text.index("đau")
            source_entity = {
                "text": "đau ",
                "type": SYMPTOM,
                "position": [start, start + 4],
                "assertions": [],
            }
            (input_dir / "1.txt").write_text(text, encoding="utf-8")
            label_path = labels_dir / "1.json"
            label_path.write_text(
                json.dumps([source_entity], ensure_ascii=False), encoding="utf-8"
            )
            (root / "dataset_metadata.json").write_text(
                json.dumps(
                    {
                        "dataset_role": "official_dev",
                        "source_provenance": "unit_test",
                    }
                ),
                encoding="utf-8",
            )

            output_path = Path(temp_dir) / "ner.jsonl"
            report = export_ner_dataset(
                input_dir,
                labels_dir,
                output_path,
                dataset_role="official_dev",
                trim_boundary_whitespace=True,
            )

            record = json.loads(output_path.read_text(encoding="utf-8").strip())
            self.assertEqual(report["boundary_whitespace_trim_count"], 1)
            self.assertEqual(record["entities"][0]["text"], "đau")
            self.assertEqual(json.loads(label_path.read_text(encoding="utf-8")), [source_entity])

    def test_optional_exact_deduplication_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "official_train"
            input_dir = root / "input"
            labels_dir = root / "labels"
            input_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            text = "Bệnh nhân ho."
            start = text.index("ho")
            entity = {
                "text": "ho",
                "type": SYMPTOM,
                "position": [start, start + 2],
                "assertions": [],
            }
            (input_dir / "1.txt").write_text(text, encoding="utf-8")
            (labels_dir / "1.json").write_text(
                json.dumps([entity, entity], ensure_ascii=False), encoding="utf-8"
            )
            (root / "dataset_metadata.json").write_text(
                json.dumps(
                    {
                        "dataset_role": "official_train",
                        "source_provenance": "unit_test",
                    }
                ),
                encoding="utf-8",
            )

            output_path = Path(temp_dir) / "ner.jsonl"
            report = export_ner_dataset(
                input_dir,
                labels_dir,
                output_path,
                dataset_role="official_train",
                deduplicate_exact_entities=True,
            )

            record = json.loads(output_path.read_text(encoding="utf-8").strip())
            self.assertEqual(report["duplicate_entity_remove_count"], 1)
            self.assertEqual(len(record["entities"]), 1)

    def test_optional_token_split_handles_label_ending_inside_typo(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "official_train"
            input_dir = root / "input"
            labels_dir = root / "labels"
            input_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            text = "Tỉnh, tiếp xúc tốtt."
            entity_text = "Tỉnh, tiếp xúc tốt"
            entity = {
                "text": entity_text,
                "type": SYMPTOM,
                "position": [0, len(entity_text)],
                "assertions": [],
            }
            (input_dir / "1.txt").write_text(text, encoding="utf-8")
            (labels_dir / "1.json").write_text(
                json.dumps([entity], ensure_ascii=False), encoding="utf-8"
            )
            (root / "dataset_metadata.json").write_text(
                json.dumps(
                    {
                        "dataset_role": "official_train",
                        "source_provenance": "unit_test",
                    }
                ),
                encoding="utf-8",
            )

            output_path = Path(temp_dir) / "ner.jsonl"
            report = export_ner_dataset(
                input_dir,
                labels_dir,
                output_path,
                dataset_role="official_train",
                split_tokens_on_entity_boundaries=True,
            )

            self.assertEqual(report["entity_boundary_token_split_count"], 1)
            record = json.loads(output_path.read_text(encoding="utf-8").strip())
            self.assertEqual(record["tokens"][-2:], ["t", "."])


if __name__ == "__main__":
    unittest.main()
