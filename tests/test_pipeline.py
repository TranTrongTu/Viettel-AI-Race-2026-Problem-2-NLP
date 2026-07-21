import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.pipeline import extract_entities
from clinical_concepts.assertions.classifier import AssertionPrediction
from clinical_concepts.schema import DIAGNOSIS, InternalSpan
from clinical_concepts.validator import validate_output_entities
from scripts.run_inference import pipeline_config_for_mode, run_directory


class FakeModelExtractor:
    def extract(self, text: str) -> list[InternalSpan]:
        start = text.index("ho")
        return [
            InternalSpan(
                start=start,
                end=start + 2,
                text=text[start : start + 2],
                type="TRIỆU_CHỨNG",
                source="fake_model",
                confidence=0.8,
                metadata={},
            )
        ]


class FakeAssertionClassifier:
    def predict(self, text, spans):
        return {
            (span.start, span.end, span.type): AssertionPrediction(
                assertions=("isHistorical",),
                probabilities={
                    "isNegated": 0.1,
                    "isFamily": 0.1,
                    "isHistorical": 0.9,
                },
            )
            for span in spans
        }


class EmptyCandidateMapper:
    def map(self, mention, entity_type):
        return []


class DiagnosisModelExtractor:
    source = "transformer_ner"

    def extract(self, text):
        return [
            InternalSpan(
                start=0,
                end=len(text),
                text=text,
                type=DIAGNOSIS,
                source=self.source,
                confidence=0.95,
                metadata={},
            )
        ]


class PipelineTest(unittest.TestCase):
    def test_unstructured_text_without_supported_signal_stays_empty(self):
        text = "Bệnh nhân ho và sốt."

        entities = extract_entities(text)

        self.assertEqual(entities, [])
        self.assertEqual(validate_output_entities(entities, text), [])

    def test_run_directory_writes_one_json_per_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            (input_dir / "1.txt").write_text("Bệnh nhân ho.", encoding="utf-8")
            (input_dir / "2.txt").write_text("Không ghi nhận sốt.", encoding="utf-8")

            summary = run_directory(input_dir, output_dir)

            self.assertEqual(summary.input_count, 2)
            self.assertEqual(summary.output_count, 2)
            self.assertEqual(summary.failed_files, ())
            self.assertEqual(json.loads((output_dir / "1.json").read_text(encoding="utf-8")), [])
            second = json.loads((output_dir / "2.json").read_text(encoding="utf-8"))
            self.assertEqual(len(second), 1)
            self.assertEqual(second[0]["text"], "sốt")
            self.assertEqual(second[0]["assertions"], ["isNegated"])

    def test_model_mode_accepts_injected_extractor(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            text = "Người bệnh ho dai dẳng."
            (input_dir / "1.txt").write_text(text, encoding="utf-8")

            summary = run_directory(
                input_dir,
                output_dir,
                mode="model",
                model_extractor=FakeModelExtractor(),
            )

            self.assertEqual(summary.failed_files, ())
            output = json.loads((output_dir / "1.json").read_text(encoding="utf-8"))
            self.assertEqual(output[0]["text"], "ho")
            self.assertEqual(output[0]["type"], "TRIỆU_CHỨNG")

    def test_inference_mode_configs_are_explicit(self):
        self.assertFalse(pipeline_config_for_mode("rule").enable_model_ner)
        self.assertTrue(pipeline_config_for_mode("model").enable_model_ner)
        self.assertFalse(pipeline_config_for_mode("model").enable_pattern_rules)
        self.assertTrue(pipeline_config_for_mode("hybrid").enable_pattern_rules)

    def test_model_assertion_mode_accepts_injected_classifier(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            input_dir = root / "input"
            output_dir = root / "output"
            input_dir.mkdir()
            (input_dir / "1.txt").write_text("Người bệnh ho dai dẳng.", encoding="utf-8")

            summary = run_directory(
                input_dir,
                output_dir,
                mode="model",
                model_extractor=FakeModelExtractor(),
                assertion_mode="model",
                assertion_classifier=FakeAssertionClassifier(),
            )

            self.assertEqual(summary.failed_files, ())
            output = json.loads((output_dir / "1.json").read_text(encoding="utf-8"))
            self.assertEqual(output[0]["assertions"], ["isHistorical"])

    def test_hybrid_assertion_mode_unions_in_stable_order(self):
        text = "Không ghi nhận sốt."
        entities = extract_entities(
            text,
            pipeline_config_for_mode("rule", assertion_mode="hybrid"),
            assertion_classifier=FakeAssertionClassifier(),
        )

        self.assertEqual(entities[0]["assertions"], ["isNegated", "isHistorical"])

    def test_model_candidate_gate_drops_only_unsupported_model_span(self):
        text = "diagnosis proposal"
        entities = extract_entities(
            text,
            pipeline_config_for_mode(
                "model",
                model_candidate_gate_types=(DIAGNOSIS,),
            ),
            model_extractor=DiagnosisModelExtractor(),
            candidate_mapper=EmptyCandidateMapper(),
        )

        self.assertEqual(entities, [])

    def test_model_candidate_gate_also_applies_to_gliner_span(self):
        class GlinerDiagnosisExtractor(DiagnosisModelExtractor):
            source = "gliner_zero_shot"

        entities = extract_entities(
            "diagnosis proposal",
            pipeline_config_for_mode(
                "model",
                model_candidate_gate_types=(DIAGNOSIS,),
            ),
            model_extractor=GlinerDiagnosisExtractor(),
            candidate_mapper=EmptyCandidateMapper(),
        )

        self.assertEqual(entities, [])


if __name__ == "__main__":
    unittest.main()
