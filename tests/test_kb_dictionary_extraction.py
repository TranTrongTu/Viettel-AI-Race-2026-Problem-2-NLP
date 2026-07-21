from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from clinical_concepts.entity_extraction.kb_dictionary import (
    KnowledgeBaseSpanExtractor,
)
from clinical_concepts.knowledge_base.storage import ConceptInput, KnowledgeBaseWriter
from clinical_concepts.schema import DIAGNOSIS, MEDICATION


def _build_index(path: Path, vocabulary: str) -> None:
    writer = KnowledgeBaseWriter(path, {"vocabulary": vocabulary})
    if vocabulary == "RXNORM":
        concept_id = writer.add_concept(
            ConceptInput(
                vocabulary="RXNORM",
                code="1191",
                preferred_name="aspirin",
                language="en",
                concept_type="IN",
                source="fixture",
            )
        )
        writer.add_alias(
            concept_id,
            "aspirin",
            language="en",
            term_type="IN",
            source="fixture",
        )
    else:
        concept_id = writer.add_concept(
            ConceptInput(
                vocabulary="ICD10",
                code="I10",
                preferred_name="tăng huyết áp",
                language="vi",
                concept_type="category",
                source="fixture",
            )
        )
        writer.add_alias(
            concept_id,
            "tăng huyết áp",
            language="vi",
            term_type="title",
            source="fixture",
        )
    writer.finish()


class KnowledgeBaseDictionaryExtractionTest(unittest.TestCase):
    def test_extracts_drug_and_extends_structured_dose(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "rx.sqlite3"
            _build_index(index, "RXNORM")
            extractor = KnowledgeBaseSpanExtractor(rxnorm_index=index)
            text = "Điều trị aspirin 100mg po daily."
            spans = extractor.extract(text)

            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].type, MEDICATION)
            self.assertEqual(spans[0].text, "aspirin 100mg po daily")
            self.assertEqual(text[spans[0].start : spans[0].end], spans[0].text)

    def test_extracts_accent_insensitive_icd_alias(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            index = Path(temp_dir) / "icd.sqlite3"
            _build_index(index, "ICD10")
            extractor = KnowledgeBaseSpanExtractor(icd10_index=index)
            text = "Tiền sử tang huyet ap nhiều năm."
            spans = extractor.extract(text)

            self.assertEqual(len(spans), 1)
            self.assertEqual(spans[0].type, DIAGNOSIS)
            self.assertEqual(spans[0].text, "tang huyet ap")

    def test_reports_loaded_alias_counts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rxnorm = root / "rx.sqlite3"
            icd = root / "icd.sqlite3"
            _build_index(rxnorm, "RXNORM")
            _build_index(icd, "ICD10")
            stats = KnowledgeBaseSpanExtractor(
                rxnorm_index=rxnorm, icd10_index=icd
            ).statistics()
            self.assertEqual(stats, {"icd10_aliases": 1, "rxnorm_aliases": 1})


if __name__ == "__main__":
    unittest.main()
