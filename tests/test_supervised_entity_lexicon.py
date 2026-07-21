import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.entity_extraction.supervised_lexicon import SupervisedEntityLexicon
from clinical_concepts.schema import DIAGNOSIS, SYMPTOM


class SupervisedEntityLexiconTest(unittest.TestCase):
    def _write_artifact(self, root: Path, *, role: str = "official_train") -> Path:
        path = root / "lexicon.json"
        path.write_text(
            json.dumps(
                {
                    "artifact_version": 1,
                    "artifact_role": "supervised_train_entity_lexicon",
                    "source_dataset_role": role,
                    "entries": [
                        {
                            "normalized": "ho khan",
                            "type": SYMPTOM,
                            "type_count": 4,
                            "type_purity": 1.0,
                            "assertion_memory": {
                                "assertions": ["isHistorical"],
                                "agreement": 0.75,
                            },
                            "candidate_memory": None,
                        },
                        {
                            "normalized": "tang huyet ap",
                            "type": DIAGNOSIS,
                            "type_count": 2,
                            "type_purity": 1.0,
                            "assertion_memory": {"assertions": [], "agreement": 1.0},
                            "candidate_memory": {
                                "candidates": ["I10"],
                                "agreement": 1.0,
                                "positive_count": 2,
                            },
                        },
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return path

    def test_extracts_original_span_and_exposes_high_agreement_memories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lexicon = SupervisedEntityLexicon(self._write_artifact(Path(temp_dir)))
            text = "Người bệnh Ho khan, tăng huyết áp."

            spans = lexicon.extract(text)

            self.assertEqual([span.text for span in spans], ["Ho khan", "tăng huyết áp"])
            self.assertEqual(lexicon.candidates("TĂNG HUYẾT ÁP", DIAGNOSIS), ["I10"])
            self.assertIsNone(
                lexicon.assertions("ho khan", SYMPTOM, minimum_agreement=0.8)
            )
            self.assertEqual(
                lexicon.assertions("ho khan", SYMPTOM, minimum_agreement=0.7),
                ["isHistorical"],
            )

    def test_refuses_non_train_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = self._write_artifact(Path(temp_dir), role="official_dev")
            with self.assertRaisesRegex(ValueError, "official_train"):
                SupervisedEntityLexicon(path)


if __name__ == "__main__":
    unittest.main()
