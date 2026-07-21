from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.knowledge_base.builders import build_icd_index, build_rxnorm_index
from clinical_concepts.knowledge_base.mapper import CandidateMapper
from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.pipeline import extract_entities
from clinical_concepts.schema import DIAGNOSIS, MEDICATION
from scripts.extract_vietnam_icd_pdf import TextFragment, extract_page_records


def _rxnorm_row(rxcui: str, name: str, tty: str = "SCD") -> str:
    fields = [
        rxcui,
        "ENG",
        "P",
        "L0001",
        "PF",
        "S0001",
        "Y",
        "RXA0001",
        "",
        "",
        "",
        "RXNORM",
        tty,
        rxcui,
        name,
        "0",
        "N",
        "4096",
    ]
    return "|".join(fields) + "|\n"


class KnowledgeBaseTests(unittest.TestCase):
    def test_vietnam_pdf_rows_handle_dagger_codes_and_negative_page_coordinates(self):
        fragments = [
            TextFragment(860.0, 10.0, "A00.0\u2020"),
            TextFragment(891.0, 10.0, "A000"),
            TextFragment(927.0, 10.0, "Cholera due to Vibrio cholerae"),
            TextFragment(1075.0, 10.0, "B\u1ec7nh t\u1ea3 do vi khu\u1ea9n t\u1ea3"),
            TextFragment(860.0, -5.0, "A00.1"),
            TextFragment(891.0, -5.0, "A001"),
            TextFragment(927.0, -5.0, "Cholera eltor"),
            TextFragment(1075.0, -5.0, "B\u1ec7nh t\u1ea3 eltor"),
            TextFragment(860.0, -20.0, "U13/9"),
            TextFragment(891.0, -20.0, "U139"),
            TextFragment(927.0, -20.0, "Emergency use of U13.9"),
            TextFragment(1075.0, -20.0, "M\u00e3 s\u1eed d\u1ee5ng kh\u1ea9n c\u1ea5p U13.9"),
        ]
        records = extract_page_records(fragments, page_number=1)
        self.assertEqual([record["code"] for record in records], ["A00.0", "A00.1", "U13.9"])
        self.assertEqual([record["compact_code"] for record in records], ["A000", "A001", "U139"])

    def test_retrieval_normalization_handles_accents_units_and_decimal_comma(self):
        value = "Tr\u00e0o-ng\u01b0\u1ee3c 10,5\u00b5g"
        self.assertEqual(normalize_term(value), "trao nguoc 10.5 ug")

    def test_build_and_retrieve_icd_and_rxnorm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            icd_source = root / "icd_source"
            icd_source.mkdir()
            records = [
                {
                    "code": "K21.0",
                    "title": "Bệnh trào ngược dạ dày - thực quản có viêm thực quản",
                    "synonyms": ["trào ngược dạ dày thực quản"],
                    "language": "vi",
                    "source": "independent_test_fixture",
                },
                {
                    "code": "J45.9",
                    "title": "Hen phế quản, không đặc hiệu",
                    "synonyms": ["hen phế quản"],
                    "language": "vi",
                    "source": "independent_test_fixture",
                },
                {
                    "code": "K20",
                    "title": "Viêm thực quản",
                    "synonyms": [],
                    "language": "vi",
                    "source": "independent_test_fixture",
                },
            ]
            (icd_source / "terms.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
            icd_output = root / "icd_output"
            icd_result = build_icd_index(icd_source, icd_output)
            self.assertEqual(icd_result["concept_count"], 3)

            rx_source = root / "rx_source"
            rrf_dir = rx_source / "rrf"
            rrf_dir.mkdir(parents=True)
            (rrf_dir / "RXNCONSO.RRF").write_text(
                _rxnorm_row("308135", "amlodipine 10 MG Oral Tablet")
                + _rxnorm_row("197361", "amlodipine 5 MG Oral Tablet")
                + _rxnorm_row("329526", "amlodipine 10 MG", tty="SCDC")
                + _rxnorm_row("329613", "calcipotriene 0.00005 MG/MG", tty="SCDC"),
                encoding="utf-8",
            )
            (rx_source / "supplemental_term_synonyms_v1.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "term_synonyms": [
                            {"canonical": "calcipotriene", "aliases": ["calcipotriol"]}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rx_output = root / "rx_output"
            rx_result = build_rxnorm_index(rx_source, rx_output)
            self.assertEqual(rx_result["concept_count"], 4)

            with KnowledgeBaseIndex(icd_output / "index.sqlite3") as index:
                matches = index.retrieve("Trào ngược dạ dày thực quản")
                self.assertEqual(matches[0].code, "K21.0")
                self.assertEqual(matches[0].match_type, "exact")
                matches = index.retrieve("trào ngược dạ dày thực quản có viêm thực quản")
                self.assertEqual(matches[0].code, "K21.0")

            with KnowledgeBaseIndex(rx_output / "index.sqlite3") as index:
                matches = index.retrieve("amlodipine 10 mg po daily", min_score=0.5)
                self.assertEqual(matches[0].code, "308135")

            with CandidateMapper(
                icd10_index=icd_output / "index.sqlite3",
                rxnorm_index=rx_output / "index.sqlite3",
            ) as mapper:
                self.assertEqual(mapper.map("hen phế quản", DIAGNOSIS), ["J45.9"])
                self.assertEqual(mapper.map("amlodipine 10 mg po daily", MEDICATION), ["308135"])
                self.assertEqual(
                    mapper.map("calcipotriol 50 mcg/g", MEDICATION),
                    ["329613"],
                )
                self.assertEqual(
                    mapper.map("calcipotriol 0,05 mg/g", MEDICATION),
                    ["329613"],
                )
                self.assertEqual(
                    mapper.map("CALCIPOTRIOL 50 µg/g", MEDICATION),
                    ["329613"],
                )

                text = (
                    "Bác sĩ kết luận: trào ngược dạ dày thực quản. "
                    "Đang dùng amlodipine 10 mg po daily."
                )
                entities = extract_entities(text, candidate_mapper=mapper)
                candidates_by_type = {entity["type"]: entity["candidates"] for entity in entities}
                self.assertEqual(candidates_by_type[DIAGNOSIS], ["K21.0"])
                self.assertEqual(candidates_by_type[MEDICATION], ["308135"])

    def test_icd_parent_mapping_prefers_small_child_set_or_unspecified_child(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            records = [
                {
                    "code": "K21",
                    "title": "Bệnh trào ngược dạ dày - thực quản",
                    "language": "vi",
                },
                {
                    "code": "K21.0",
                    "title": "Bệnh trào ngược dạ dày - thực quản kèm viêm thực quản",
                    "language": "vi",
                },
                {
                    "code": "K21.9",
                    "title": "Bệnh trào ngược dạ dày - thực quản không kèm viêm thực quản",
                    "language": "vi",
                },
                {
                    "code": "E05",
                    "title": "Nhiễm độc tuyến giáp [cường giáp]",
                    "synonyms": ["cường giáp"],
                    "language": "vi",
                },
                {
                    "code": "E05.0",
                    "title": "Cường giáp kèm bướu lan tỏa",
                    "language": "vi",
                },
                {
                    "code": "E05.1",
                    "title": "Cường giáp kèm bướu đơn nhân",
                    "language": "vi",
                },
                {
                    "code": "E05.2",
                    "title": "Cường giáp kèm bướu đa nhân",
                    "language": "vi",
                },
                {
                    "code": "E05.9",
                    "title": "Nhiễm độc tuyến giáp [cường giáp], không xác định",
                    "language": "vi",
                },
                {
                    "code": "N39.0",
                    "title": "Nhiễm trùng đường tiết niệu, vị trí không xác định",
                    "synonyms": ["nhiễm trùng đường tiểu", "nhiễm khuẩn đường tiểu"],
                    "language": "vi",
                },
                {
                    "code": "L40.0",
                    "title": "Bệnh vảy nến thể thông thường",
                    "synonyms": ["vảy nến thể mảng", "plaque psoriasis"],
                    "language": "vi",
                },
            ]
            (source / "terms.jsonl").write_text(
                "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                encoding="utf-8",
            )
            output = root / "index"
            build_icd_index(source, output)

            with CandidateMapper(icd10_index=output / "index.sqlite3") as mapper:
                self.assertEqual(
                    mapper.map("bệnh trào ngược dạ dày thực quản", DIAGNOSIS),
                    ["K21.0", "K21.9"],
                )
                self.assertEqual(mapper.map("cường giáp", DIAGNOSIS), ["E05.9"])
                self.assertEqual(
                    mapper.map("nhiễm khuẩn đường tiểu", DIAGNOSIS),
                    ["N39.0"],
                )
                self.assertEqual(mapper.map("plaque psoriasis", DIAGNOSIS), ["L40.0"])


if __name__ == "__main__":
    unittest.main()
