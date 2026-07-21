import unittest

from clinical_concepts.evaluation.draft_batch import (
    find_uncovered_label_occurrences,
    parse_draft_batch,
)
from clinical_concepts.schema import DIAGNOSIS, IS_FAMILY, IS_NEGATED, SYMPTOM


class DraftBatchTest(unittest.TestCase):
    def test_parser_aligns_repeated_family_and_negated_occurrences(self):
        raw = """Mã: 0006
Nội dung:
Tiền sử suy tim đã ổn. Hiện không sốt. Mẹ bệnh nhân cũng mắc suy tim.

Thực thể:
- "suy tim" | CHẨN_ĐOÁN | assertion: HISTORICAL | ICD-10: needs_expert_review
- "sốt" | TRIỆU_CHỨNG | assertion: ABSENT
- "suy tim" | CHẨN_ĐOÁN | assertion: FAMILY | ICD-10: needs_expert_review

Provenance draft:
- template_family: unit_test_family
- document_style: unit test
- concept_families: [cardiology]
- generation_status: llm_assisted_draft
"""
        documents, issues = parse_draft_batch(raw)

        self.assertEqual(issues, [])
        self.assertEqual(len(documents), 1)
        document = documents[0]
        self.assertFalse(any(issue.severity == "error" for issue in document.issues))
        diagnoses = [entity for entity in document.entities if entity["type"] == DIAGNOSIS]
        self.assertEqual(len(diagnoses), 2)
        family = next(entity for entity in diagnoses if entity["assertions"] == [IS_FAMILY])
        self.assertEqual(
            document.text[family["position"][0] : family["position"][1]], "suy tim"
        )
        self.assertGreater(family["position"][0], 40)
        symptom = next(entity for entity in document.entities if entity["type"] == SYMPTOM)
        self.assertEqual(symptom["assertions"], [IS_NEGATED])

    def test_parser_rejects_entity_that_is_not_an_exact_substring(self):
        raw = """Mã: 0006
Nội dung:
Bệnh nhân đau ngực.
Thực thể:
- "đau bụng" | TRIỆU_CHỨNG
Provenance draft:
- template_family: unit_test_missing
- document_style: unit test
- concept_families: [symptom]
- generation_status: llm_assisted_draft
"""
        documents, _ = parse_draft_batch(raw)

        codes = {issue.code for issue in documents[0].issues}
        self.assertIn("entity_not_substring", codes)

    def test_occurrence_audit_accepts_mention_covered_by_longer_same_type_span(self):
        text = "Chẩn đoán suy tim mất bù. Tiền sử suy tim mạn."
        long_text = "suy tim mất bù"
        short_text = "suy tim"
        long_start = text.index(long_text)
        short_start = text.rindex(short_text)
        entities = [
            {
                "text": long_text,
                "type": DIAGNOSIS,
                "position": [long_start, long_start + len(long_text)],
            },
            {
                "text": short_text,
                "type": DIAGNOSIS,
                "position": [short_start, short_start + len(short_text)],
            },
        ]

        uncovered = find_uncovered_label_occurrences(text, entities)

        self.assertEqual(uncovered, [])

    def test_occurrence_audit_reports_repeated_uncovered_mention(self):
        text = "Hb 9 g/dL. Kiểm tra lại Hb sau truyền máu."
        second_start = text.rindex("Hb")
        entities = [
            {"text": "Hb", "type": "TÊN_XÉT_NGHIỆM", "position": [0, 2]}
        ]

        uncovered = find_uncovered_label_occurrences(text, entities)

        self.assertEqual(
            uncovered[0]["uncovered_positions"],
            [[second_start, second_start + 2]],
        )


if __name__ == "__main__":
    unittest.main()
