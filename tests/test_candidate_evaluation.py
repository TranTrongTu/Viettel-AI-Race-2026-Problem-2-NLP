from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.evaluation.candidate_annotations import (
    parse_candidate_annotation_set,
)
from clinical_concepts.io import read_json, write_json
from scripts.apply_candidate_annotations import apply_annotations
from scripts.evaluate_candidate_mapping import evaluate_candidate_directories


DIAGNOSIS = "CHẨN_ĐOÁN"
MEDICATION = "THUỐC"


def _annotation_value() -> dict:
    return {
        "schema_version": 1,
        "dataset_role": "independent_dev",
        "annotation_version": "test-v1",
        "public_test_used": False,
        "model_predictions_used_as_label_source": False,
        "annotation_blinded_to_model_predictions": True,
        "annotations": [
            {
                "text": "nhiễm trùng đường tiểu",
                "type": DIAGNOSIS,
                "candidates": ["N39.0"],
                "status": "adjudicated",
                "rationale": "Unspecified urinary tract infection.",
                "evidence": [{"code": "N39.0"}],
            },
            {
                "text": "nitrofurantoin 100 mg",
                "type": MEDICATION,
                "candidates": ["1648758", "1648759"],
                "status": "needs_expert_review",
                "rationale": "Formulation is missing.",
                "evidence": [{"code": "1648758"}, {"code": "1648759"}],
            },
        ],
    }


def _entity(text: str, entity_type: str, start: int) -> dict:
    return {
        "text": text,
        "type": entity_type,
        "candidates": [],
        "assertions": [],
        "position": [start, start + len(text)],
    }


def _create_index(path: Path, vocabulary: str, codes: list[str]) -> None:
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("CREATE TABLE concepts (code TEXT NOT NULL)")
    connection.execute(
        "INSERT INTO metadata(key, value) VALUES ('vocabulary', ?)",
        (json.dumps(vocabulary),),
    )
    connection.executemany("INSERT INTO concepts(code) VALUES (?)", [(code,) for code in codes])
    connection.commit()
    connection.close()


class CandidateAnnotationTests(unittest.TestCase):
    def test_annotation_parser_rejects_duplicate_keys(self):
        value = _annotation_value()
        value["annotations"].append(dict(value["annotations"][0]))

        with self.assertRaisesRegex(ValueError, "duplicate candidate annotation"):
            parse_candidate_annotation_set(value)

    def test_apply_and_evaluate_only_adjudicated_annotations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            labels = root / "labels"
            predictions = root / "predictions"
            annotations_path = root / "candidate_annotations.json"
            metadata_path = root / "dataset_metadata.json"
            icd_index = root / "icd.sqlite3"
            rxnorm_index = root / "rxnorm.sqlite3"
            entities = [
                _entity("nhiễm trùng đường tiểu", DIAGNOSIS, 0),
                _entity("nitrofurantoin 100 mg", MEDICATION, 30),
            ]
            write_json(labels / "0001.json", entities)
            write_json(annotations_path, _annotation_value())
            write_json(metadata_path, {"dataset_role": "independent_dev"})
            _create_index(icd_index, "ICD10", ["N39.0", "O86.2"])
            _create_index(rxnorm_index, "RXNORM", ["1648758", "1648759"])

            result = apply_annotations(labels, annotations_path, metadata_path)

            applied = read_json(labels / "0001.json")
            self.assertEqual(applied[0]["candidates"], ["N39.0"])
            self.assertEqual(applied[1]["candidates"], [])
            self.assertEqual(result["adjudicated_occurrences"], 1)
            self.assertEqual(result["unresolved_occurrences"], 1)
            self.assertFalse(result["candidate_labels_complete"])

            predicted = [dict(applied[0]), dict(applied[1])]
            predicted[0]["candidates"] = ["O86.2", "N39.0"]
            predicted[1]["candidates"] = ["1648758"]
            write_json(predictions / "0001.json", predicted)

            report = evaluate_candidate_directories(
                labels,
                predictions,
                annotations_path,
                icd_index=icd_index,
                rxnorm_index=rxnorm_index,
            )

            occurrence = report["occurrence_micro"]
            self.assertEqual(occurrence["evaluated_occurrences"], 1)
            self.assertEqual(occurrence["top_k_accuracy"]["1"], 0.0)
            self.assertEqual(occurrence["top_k_accuracy"]["2"], 1.0)
            self.assertEqual(occurrence["mean_jaccard"], 0.5)
            self.assertEqual(report["annotation_summary"]["unresolved_occurrences"], 1)
            self.assertEqual(report["error_taxonomy"]["top_k_hit_wrong_top1"], 1)
            self.assertEqual(report["unknown_knowledge_base_codes"], [])


if __name__ == "__main__":
    unittest.main()
