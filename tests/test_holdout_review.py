from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.evaluation.holdout_review import (
    prepare_holdout_review,
    promote_reviewed_holdout,
    triage_holdout_review,
    validate_holdout_review,
)
from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base.storage import ConceptInput, KnowledgeBaseWriter
from clinical_concepts.schema import DIAGNOSIS


def _build_index(path: Path, vocabulary: str, code: str, name: str) -> None:
    writer = KnowledgeBaseWriter(path, {"vocabulary": vocabulary})
    try:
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


class HoldoutReviewTest(unittest.TestCase):
    def _fixture(self, root: Path) -> dict[str, Path]:
        draft = root / "draft"
        (draft / "input").mkdir(parents=True)
        (draft / "labels").mkdir()
        text = "Chẩn đoán hen phế quản.\n"
        mention = "hen phế quản"
        start = text.index(mention)
        entity = {
            "text": mention,
            "type": DIAGNOSIS,
            "candidates": [],
            "assertions": [],
            "position": [start, start + len(mention)],
        }
        (draft / "input" / "0006.txt").write_text(text, encoding="utf-8")
        write_json(draft / "labels" / "0006.json", [entity])
        write_json(
            draft / "dataset_metadata.json",
            {
                "dataset_role": "synthetic_robustness_draft",
                "dataset_version": "draft_v1",
                "source_sha256": "abc",
                "source_provenance": "llm_assisted_test",
            },
        )
        write_json(
            draft / "candidate_review_queue.json",
            [
                {
                    "document_id": "0006",
                    "text": mention,
                    "type": DIAGNOSIS,
                    "position": [start, start + len(mention)],
                    "raw_candidate": "needs_expert_review",
                    "review_status": "needs_expert_review",
                    "retrieval_candidates": [
                        {
                            "code": "J45.9",
                            "preferred_name": mention,
                            "matched_alias": mention,
                            "score": 1.0,
                            "match_type": "exact",
                        }
                    ],
                }
            ],
        )
        (draft / "draft_provenance.jsonl").write_text(
            json.dumps(
                {
                    "document_id": "0006",
                    "template_family": "unseen_manual_review",
                    "document_style": "consult",
                    "concept_families": "[respiratory]",
                    "generation_status": "llm_assisted_draft",
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        reference = root / "reference"
        (reference / "input").mkdir(parents=True)
        (reference / "labels").mkdir()
        write_json(
            reference / "dataset_metadata.json",
            {
                "template_families": [],
                "concept_partition": "reference_concepts",
            },
        )

        icd = root / "icd.sqlite3"
        rxnorm = root / "rxnorm.sqlite3"
        _build_index(icd, "ICD10", "J45.9", mention)
        _build_index(rxnorm, "RXNORM", "308135", "amlodipine 10 MG")
        review = root / "review"
        prepare_holdout_review(draft, review)
        return {
            "draft": draft,
            "review": review,
            "reference": reference,
            "icd": icd,
            "rxnorm": rxnorm,
        }

    def test_pending_workspace_is_not_promotable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            fixture = self._fixture(Path(temp_dir))

            report = validate_holdout_review(
                fixture["review"],
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )

            self.assertFalse(report["ready_to_promote"])
            codes = {issue["code"] for issue in report["issues"]}
            self.assertIn("document_review_pending", codes)
            self.assertIn("candidate_decision_pending", codes)

    def test_triage_adds_non_binding_exact_proposal(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fixture = self._fixture(root)

            report = triage_holdout_review(
                fixture["review"], root / "triage.json"
            )

            decisions = read_json(fixture["review"] / "candidate_decisions.json")
            self.assertEqual(decisions[0]["system_triage_tier"], "exact_single")
            self.assertEqual(decisions[0]["system_proposed_candidates"], ["J45.9"])
            self.assertEqual(decisions[0]["decision_status"], "pending")
            self.assertEqual(decisions[0]["selected_candidates"], [])
            self.assertEqual(report["summary"]["human_adjudicated_count"], 0)

    def test_two_person_review_and_adjudication_can_be_promoted(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fixture = self._fixture(root)
            review_root = fixture["review"]
            document_reviews = read_json(review_root / "document_reviews.json")
            document_reviews[0].update(
                {
                    "review_status": "approved",
                    "completeness_confirmed": True,
                    "span_type_assertion_confirmed": True,
                    "source_independence_confirmed": True,
                    "split_review_status": "approved",
                    "annotator_id": "human_a",
                    "reviewer_id": "human_b",
                }
            )
            write_json(review_root / "document_reviews.json", document_reviews)
            decisions = read_json(review_root / "candidate_decisions.json")
            decisions[0].update(
                {
                    "decision_status": "adjudicated",
                    "selected_candidates": ["J45.9"],
                    "adjudicator_id": "human_b",
                }
            )
            write_json(review_root / "candidate_decisions.json", decisions)

            report = validate_holdout_review(
                review_root,
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
            )
            self.assertTrue(report["ready_to_promote"])

            holdout = root / "holdout"
            (holdout / "input").mkdir(parents=True)
            (holdout / "labels").mkdir()
            (holdout / "annotation_log.jsonl").write_text("", encoding="utf-8")
            write_json(
                holdout / "dataset_metadata.json",
                {
                    "dataset_role": "manual_holdout",
                    "sealed": False,
                    "source_provenance": "independent",
                },
            )
            result = promote_reviewed_holdout(
                review_root,
                holdout,
                reference_roots=[fixture["reference"]],
                icd_index=fixture["icd"],
                rxnorm_index=fixture["rxnorm"],
                validation_report_path=root / "review_report.json",
            )

            self.assertEqual(result["promoted_document_count"], 1)
            promoted = read_json(holdout / "labels" / "0006.json")
            self.assertEqual(promoted[0]["candidates"], ["J45.9"])
            provenance = json.loads(
                (holdout / "annotation_log.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(
                provenance["source_type"], "llm_assisted_human_adjudicated"
            )


if __name__ == "__main__":
    unittest.main()
