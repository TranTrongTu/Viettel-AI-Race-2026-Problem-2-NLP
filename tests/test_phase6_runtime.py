from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from clinical_concepts.runtime import load_phase6_config
from clinical_concepts.submission import (
    create_submission_archive,
    validate_output_directory,
)
from scripts.run_inference import _validate_frozen_cli, parse_args, run_directory


ROOT = Path(__file__).resolve().parents[1]


class Phase6RuntimeTest(unittest.TestCase):
    def test_production_config_locks_promoted_pipeline(self):
        config = load_phase6_config(ROOT / "configs" / "phase6_production.json")
        defaults = config.inference_defaults()

        self.assertEqual(defaults["mode"], "rule")
        self.assertEqual(defaults["kb_span_mode"], "off")
        self.assertEqual(defaults["assertion_mode"], "hybrid")
        self.assertEqual(defaults["candidate_mode"], "hybrid")
        self.assertEqual(defaults["reranker_vocabularies"], ("RXNORM",))

        args = parse_args(
            [
                "--config",
                str(ROOT / "configs" / "phase6_production.json"),
                "--candidate-mode",
                "lexical",
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot override"):
            _validate_frozen_cli(args, config)

    def test_recovery_config_locks_hybrid_kb_pipeline(self):
        config = load_phase6_config(ROOT / "configs" / "phase7_production_v2.json")
        defaults = config.inference_defaults()

        self.assertEqual(defaults["mode"], "hybrid")
        self.assertEqual(defaults["kb_span_mode"], "all")
        self.assertEqual(defaults["ner_min_confidence"], 0.6)
        self.assertEqual(defaults["assertion_mode"], "rule")

        args = parse_args(
            [
                "--config",
                str(ROOT / "configs" / "phase7_production_v2.json"),
                "--kb-span-mode",
                "off",
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot override"):
            _validate_frozen_cli(args, config)

    def test_v3_config_locks_type_specific_ner_thresholds(self):
        config = load_phase6_config(ROOT / "configs" / "phase7_production_v3.json")
        defaults = config.inference_defaults()

        self.assertEqual(defaults["ner_min_confidence_by_type"]["CHẨN_ĐOÁN"], 0.9)
        self.assertEqual(defaults["ner_min_confidence_by_type"]["THUỐC"], 0.8)
        self.assertEqual(defaults["ner_maximum_characters_by_type"], {})

        args = parse_args(
            [
                "--config",
                str(ROOT / "configs" / "phase7_production_v3.json"),
                "--ner-min-confidence-by-type",
                "diagnosis=0.6",
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot override"):
            _validate_frozen_cli(args, config)

    def test_v4_config_locks_ontology_candidate_gate(self):
        config = load_phase6_config(ROOT / "configs" / "phase7_production_v4.json")
        defaults = config.inference_defaults()

        self.assertEqual(defaults["model_candidate_gate_types"], ("CHẨN_ĐOÁN",))
        self.assertEqual(defaults["ner_min_confidence_by_type"]["CHẨN_ĐOÁN"], 0.9)

        args = parse_args(
            [
                "--config",
                str(ROOT / "configs" / "phase7_production_v4.json"),
                "--model-candidate-gate-types",
                "medication",
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot override"):
            _validate_frozen_cli(args, config)

    def test_v5_config_locks_gliner_backend_and_windows(self):
        config = load_phase6_config(ROOT / "configs" / "phase7_production_v5.json")
        defaults = config.inference_defaults()

        self.assertEqual(defaults["ner_backend"], "gliner")
        self.assertEqual(defaults["gliner_label_profile"], "discovery")
        self.assertEqual(defaults["gliner_maximum_words"], 300)
        self.assertEqual(defaults["gliner_overlap_words"], 48)
        self.assertEqual(defaults["ner_min_confidence_by_type"]["TRIỆU_CHỨNG"], 0.25)

        args = parse_args(
            [
                "--config",
                str(ROOT / "configs" / "phase7_production_v5.json"),
                "--ner-backend",
                "transformer",
            ]
        )
        with self.assertRaisesRegex(ValueError, "cannot override"):
            _validate_frozen_cli(args, config)

    def test_runtime_log_is_aggregate_and_contains_no_input_names_or_text(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            log_path = root / "runtime.json"
            input_dir.mkdir()
            (input_dir / "secret-note.txt").write_text(
                "Khong co dau hieu duoc ho tro.", encoding="utf-8"
            )

            summary = run_directory(
                input_dir,
                output_dir,
                runtime_log_path=log_path,
                runtime_context={"profile_name": "phase6-test"},
            )

            self.assertEqual(summary.output_count, 1)
            raw = log_path.read_text(encoding="utf-8")
            report = json.loads(raw)
            self.assertNotIn("secret-note", raw)
            self.assertNotIn("Khong co dau hieu", raw)
            self.assertFalse(report["contains_clinical_text"])
            self.assertFalse(report["contains_input_file_names"])
            self.assertEqual(report["batch"]["input_count"], 1)

    def test_validator_rejects_extra_files_and_packaging_is_deterministic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            for stem in ("1", "2"):
                (input_dir / f"{stem}.txt").write_text("plain text", encoding="utf-8")
                (output_dir / f"{stem}.json").write_text("[]\n", encoding="utf-8")

            first = root / "first.zip"
            second = root / "second.zip"
            first_report = create_submission_archive(
                input_dir=input_dir,
                output_dir=output_dir,
                zip_path=first,
            )
            second_report = create_submission_archive(
                input_dir=input_dir,
                output_dir=output_dir,
                zip_path=second,
            )

            self.assertEqual(first.read_bytes(), second.read_bytes())
            self.assertEqual(first_report["archive_sha256"], second_report["archive_sha256"])
            with zipfile.ZipFile(first) as archive:
                self.assertEqual(archive.namelist(), ["output/1.json", "output/2.json"])

            overwritten_report = create_submission_archive(
                input_dir=input_dir,
                output_dir=output_dir,
                zip_path=first,
                force=True,
            )
            self.assertEqual(
                first_report["archive_sha256"],
                overwritten_report["archive_sha256"],
            )

            (output_dir / "notes.txt").write_text("not allowed", encoding="utf-8")
            validation = validate_output_directory(input_dir, output_dir)
            self.assertFalse(validation["valid"])
            self.assertIn("notes.txt", " ".join(validation["issues"]))

    def test_failed_rerun_does_not_leave_stale_output(self):
        class FailingExtractor:
            def extract(self, text):
                raise RuntimeError("fixture failure")

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            output_dir.mkdir()
            (input_dir / "1.txt").write_text("plain text", encoding="utf-8")
            stale = output_dir / "1.json"
            stale.write_text("[]\n", encoding="utf-8")

            summary = run_directory(
                input_dir,
                output_dir,
                mode="model",
                model_extractor=FailingExtractor(),
            )

            self.assertEqual(summary.failed_files, ("1.txt",))
            self.assertFalse(stale.exists())


if __name__ == "__main__":
    unittest.main()
