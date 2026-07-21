import unittest

from clinical_concepts.assertions.rules import rule_provenance as assertion_provenance
from clinical_concepts.entity_extraction.lab_parser import rule_provenance as lab_provenance
from clinical_concepts.entity_extraction.rule_based import rule_provenance as pattern_provenance
from clinical_concepts.entity_extraction.section_parser import rule_provenance as section_provenance
from clinical_concepts.pipeline import extract_entities
from clinical_concepts.validator import validate_output_entities


class RuleBaselineTest(unittest.TestCase):
    def test_extracts_general_clinical_structures_and_assertions(self):
        text = (
            "Bệnh nhân than phiền đau tức ngực nhưng phủ nhận nôn ói. "
            "Tiền căn ghi nhận viêm gan B. "
            "Bố người bệnh mắc bệnh mạch vành. "
            "Đơn thuốc trước đây có carvedilol 6,25 mg. "
            "Kết quả Troponin I là 12 ng/L. "
            "Nhận định: suy tim."
        )

        entities = extract_entities(text)
        by_text = {entity["text"]: entity for entity in entities}

        self.assertEqual(validate_output_entities(entities, text), [])
        self.assertEqual(by_text["đau tức ngực"]["type"], "TRIỆU_CHỨNG")
        self.assertEqual(by_text["đau tức ngực"]["assertions"], [])
        self.assertEqual(by_text["nôn ói"]["assertions"], ["isNegated"])
        self.assertEqual(by_text["viêm gan B"]["assertions"], ["isHistorical"])
        self.assertEqual(by_text["bệnh mạch vành"]["assertions"], ["isFamily"])
        self.assertEqual(by_text["carvedilol 6,25 mg"]["type"], "THUỐC")
        self.assertEqual(by_text["carvedilol 6,25 mg"]["assertions"], ["isHistorical"])
        self.assertEqual(by_text["Troponin I"]["type"], "TÊN_XÉT_NGHIỆM")
        self.assertEqual(by_text["12 ng/L"]["type"], "KẾT_QUẢ_XÉT_NGHIỆM")
        self.assertEqual(by_text["suy tim"]["type"], "CHẨN_ĐOÁN")

    def test_every_rule_group_has_independent_provenance(self):
        provenance = (
            pattern_provenance()
            + lab_provenance()
            + section_provenance()
            + assertion_provenance()
        )

        self.assertTrue(provenance)
        for rule in provenance:
            source = str(rule["source"])
            self.assertTrue(source)
            self.assertNotIn("public", source.casefold())
            self.assertNotIn("test/", source.casefold())

    def test_extracts_bare_bullets_by_section_semantics(self):
        text = (
            "TRIỆU CHỨNG\n"
            "- đau lưng\n"
            "- Không có sốt\n"
            "TIỀN SỬ BỆNH\n"
            "- viêm gan mạn\n"
            "CHẨN ĐOÁN\n"
            "- thoát vị đĩa đệm\n"
        )

        entities = extract_entities(text)
        by_text = {entity["text"]: entity for entity in entities}

        self.assertEqual(by_text["đau lưng"]["type"], "TRIỆU_CHỨNG")
        self.assertEqual(by_text["sốt"]["assertions"], ["isNegated"])
        self.assertEqual(by_text["viêm gan mạn"]["assertions"], ["isHistorical"])
        self.assertEqual(by_text["thoát vị đĩa đệm"]["type"], "CHẨN_ĐOÁN")


if __name__ == "__main__":
    unittest.main()
