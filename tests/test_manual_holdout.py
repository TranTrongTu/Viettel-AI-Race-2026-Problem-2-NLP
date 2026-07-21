from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.evaluation.holdout import (
    freeze_manual_holdout,
    validate_manual_holdout,
    verify_frozen_holdout,
)
from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base.storage import ConceptInput, KnowledgeBaseWriter
from clinical_concepts.schema import DIAGNOSIS


def _build_index(path: Path, vocabulary: str, concepts: list[tuple[str, str]]) -> None:
    writer = KnowledgeBaseWriter(path, {"vocabulary": vocabulary})
    try:
        for code, name in concepts:
            writer.add_concept(
                ConceptInput(
                    vocabulary=vocabulary,
                    code=code,
                    preferred_name=name,
                    language="vi" if vocabulary == "ICD10" else "en",
                    concept_type="category" if vocabulary == "ICD10" else "SCD",
                    source="unit_test_fixture",
                )
            )
        writer.finish()
    except Exception:
        writer.close()
        raise


def _entity(text: str, mention: str, code: str) -> dict[str, object]:
    start = text.index(mention)
    return {
        "text": mention,
        "type": DIAGNOSIS,
        "candidates": [code],
        "assertions": [],
        "position": [start, start + len(mention)],
    }


class ManualHoldoutTest(unittest.TestCase):
    def _fixture(self, project: Path) -> dict[str, Path]:
        icd_index = project / "kb" / "icd.sqlite3"
        rxnorm_index = project / "kb" / "rxnorm.sqlite3"
        _build_index(
            icd_index,
            "ICD10",
            [("I10", "Tăng huyết áp"), ("J45.9", "Hen phế quản")],
        )
        _build_index(rxnorm_index, "RXNORM", [("308135", "amlodipine 10 MG")])

        reference = project / "data" / "reference"
        (reference / "input").mkdir(parents=True)
        (reference / "labels").mkdir()
        reference_text = "Chẩn đoán tăng huyết áp."
        (reference / "input" / "0001.txt").write_text(reference_text, encoding="utf-8")
        write_json(
            reference / "labels" / "0001.json",
            [_entity(reference_text, "tăng huyết áp", "I10")],
        )
        write_json(
            reference / "dataset_metadata.json",
            {
                "dataset_role": "synthetic_train",
                "template_families": ["train_template"],
                "concept_partition": "train_concepts",
            },
        )

        holdout = project / "data" / "manual_holdout_v1"
        (holdout / "input").mkdir(parents=True)
        (holdout / "labels").mkdir()
        holdout_text = "Khám chuyên khoa kết luận hen phế quản."
        (holdout / "input" / "0001.txt").write_text(holdout_text, encoding="utf-8")
        write_json(
            holdout / "labels" / "0001.json",
            [_entity(holdout_text, "hen phế quản", "J45.9")],
        )
        write_json(
            holdout / "dataset_metadata.json",
            {
                "dataset_role": "manual_holdout",
                "dataset_version": "manual_holdout_v1",
                "source_provenance": "independently_authored_manual_clinical_notes",
                "status": "collecting",
                "sealed": False,
                "target_document_count": {"minimum": 1, "maximum": 2},
                "document_count": 0,
                "entity_count": 0,
                "candidate_labels_complete": False,
                "concept_partition": "manual_holdout_concepts",
                "public_test_used": False,
                "shadow_data_used": False,
                "frozen_pipeline_version": None,
                "first_evaluation_at": None,
            },
        )
        provenance = {
            "document_id": "0001",
            "source_type": "manually_authored",
            "source_reference": "unit_test_independent_authoring",
            "public_test_used": False,
            "shadow_data_used": False,
            "template_family": "manual_consult_note",
            "document_style": "specialist_consult",
            "concept_families": ["respiratory_diagnosis"],
            "author_id": "author_a",
            "annotator_ids": ["annotator_b"],
            "reviewer_ids": ["reviewer_c"],
        }
        (holdout / "annotation_log.jsonl").write_text(
            json.dumps(provenance, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return {
            "project": project,
            "holdout": holdout,
            "reference": reference,
            "icd": icd_index,
            "rxnorm": rxnorm_index,
        }

    def test_validator_accepts_independent_complete_holdout(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))

            report = validate_manual_holdout(
                fixture["holdout"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )

            self.assertTrue(report["ready_to_freeze"])
            self.assertEqual(report["summary"]["document_count"], 1)
            self.assertEqual(report["summary"]["entity_count"], 1)
            self.assertTrue(report["summary"]["candidate_labels_complete"])

    def test_validator_rejects_unknown_candidate_and_template_leakage(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))
            label_path = fixture["holdout"] / "labels" / "0001.json"
            labels = read_json(label_path)
            labels[0]["candidates"] = ["UNKNOWN"]
            write_json(label_path, labels)
            log_path = fixture["holdout"] / "annotation_log.jsonl"
            provenance = json.loads(log_path.read_text(encoding="utf-8"))
            provenance["template_family"] = "train_template"
            log_path.write_text(
                json.dumps(provenance, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            report = validate_manual_holdout(
                fixture["holdout"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )

            self.assertFalse(report["ready_to_freeze"])
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("candidate_unknown_code", codes)
            self.assertIn("split_template_overlap", codes)

    def test_freeze_manifest_detects_later_file_changes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))
            pipeline_file = fixture["project"] / "src" / "pipeline.py"
            pipeline_file.parent.mkdir()
            pipeline_file.write_text("PIPELINE_VERSION = 'phase2-v2'\n", encoding="utf-8")
            report_path = fixture["project"] / "logs" / "validation.json"

            result = freeze_manual_holdout(
                fixture["holdout"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
                frozen_pipeline_version="phase2-v2",
                project_root=fixture["project"],
                validation_report_path=report_path,
                pipeline_files=[pipeline_file],
            )

            self.assertTrue(result["sealed"])
            metadata = read_json(fixture["holdout"] / "dataset_metadata.json")
            self.assertTrue(metadata["sealed"])
            self.assertEqual(metadata["frozen_pipeline_version"], "phase2-v2")
            verification = verify_frozen_holdout(
                fixture["holdout"], project_root=fixture["project"]
            )
            self.assertTrue(verification["valid"])

            input_path = fixture["holdout"] / "input" / "0001.txt"
            input_path.write_text(
                input_path.read_text(encoding="utf-8") + " ", encoding="utf-8"
            )
            verification = verify_frozen_holdout(
                fixture["holdout"], project_root=fixture["project"]
            )
            self.assertFalse(verification["valid"])
            self.assertTrue(
                any("tracked file size changed" in issue for issue in verification["issues"])
            )

    def test_validator_accepts_two_person_adjudicated_llm_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))
            log_path = fixture["holdout"] / "annotation_log.jsonl"
            provenance = json.loads(log_path.read_text(encoding="utf-8"))
            provenance.pop("author_id")
            provenance.update(
                {
                    "source_type": "llm_assisted_human_adjudicated",
                    "generator_id": "llm_generator",
                    "generation_status": "llm_assisted_draft_human_adjudicated",
                    "annotator_ids": ["human_a"],
                    "reviewer_ids": ["human_b"],
                }
            )
            log_path.write_text(
                json.dumps(provenance, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            report = validate_manual_holdout(
                fixture["holdout"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )

            self.assertTrue(report["ready_to_freeze"])

    def test_validator_rejects_single_person_llm_adjudication(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))
            log_path = fixture["holdout"] / "annotation_log.jsonl"
            provenance = json.loads(log_path.read_text(encoding="utf-8"))
            provenance.pop("author_id")
            provenance.update(
                {
                    "source_type": "llm_assisted_human_adjudicated",
                    "generator_id": "llm_generator",
                    "generation_status": "llm_assisted_draft_human_adjudicated",
                    "annotator_ids": ["human_a"],
                    "reviewer_ids": ["human_a"],
                }
            )
            log_path.write_text(
                json.dumps(provenance, ensure_ascii=False) + "\n", encoding="utf-8"
            )

            report = validate_manual_holdout(
                fixture["holdout"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )

            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("provenance_two_person_review", codes)


if __name__ == "__main__":
    unittest.main()
