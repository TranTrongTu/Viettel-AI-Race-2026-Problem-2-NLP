from __future__ import annotations

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from clinical_concepts.evaluation.candidate_errors import analyze_candidate_errors
from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.retrieval import CandidateMatch
from clinical_concepts.knowledge_base.mapper import CandidateMapper
from clinical_concepts.knowledge_base.storage import ConceptInput, KnowledgeBaseWriter
from clinical_concepts.reranking.dataset import build_reranker_pair_dataset
from clinical_concepts.reranking.baseline import evaluate_pair_lexical_baseline
from clinical_concepts.reranking.baseline import load_pair_rows
from clinical_concepts.reranking.holdout import (
    build_candidate_holdout,
    record_candidate_holdout_evaluation,
    verify_candidate_holdout,
)
from clinical_concepts.reranking.training import (
    evaluate_score_ablation,
    summarize_group_scores,
)
from clinical_concepts.reranking.model import TransformerCandidateReranker
from clinical_concepts.schema import DIAGNOSIS, MEDICATION
from scripts.validate_phase5_reranker_dataset import validate_phase5_pairs
from scripts.build_official_candidate_reranker_dataset import _concept_split


def _build_index(path: Path, vocabulary: str, rows: list[tuple[str, str, str]]) -> None:
    writer = KnowledgeBaseWriter(
        path,
        {"schema_version": 1, "vocabulary": vocabulary, "source_files": []},
    )
    for code, preferred, alias in rows:
        concept_id = writer.add_concept(
            ConceptInput(
                vocabulary=vocabulary,
                code=code,
                preferred_name=preferred,
                language="vi" if vocabulary == "ICD10" else "en",
                concept_type="category" if vocabulary == "ICD10" else "SCD",
                source="independent_phase5_fixture",
                preference_rank=0,
            )
        )
        writer.add_alias(
            concept_id,
            preferred,
            language="vi" if vocabulary == "ICD10" else "en",
            term_type="preferred",
            source="independent_phase5_fixture",
            is_preferred=True,
        )
        writer.add_alias(
            concept_id,
            alias,
            language="vi" if vocabulary == "ICD10" else "en",
            term_type="synonym",
            source="independent_phase5_fixture",
        )
    writer.finish()


def _annotations() -> dict:
    return {
        "schema_version": 1,
        "dataset_role": "independent_dev",
        "annotation_version": "phase5-test-v1",
        "public_test_used": False,
        "model_predictions_used_as_label_source": False,
        "annotation_blinded_to_model_predictions": True,
        "annotations": [
            {
                "text": "heldout diagnosis",
                "type": DIAGNOSIS,
                "candidates": ["Z99"],
                "status": "adjudicated",
                "rationale": "Independent held-out diagnosis fixture.",
                "evidence": [{"code": "Z99"}],
            },
            {
                "text": "heldout drug 10 mg",
                "type": MEDICATION,
                "candidates": ["999"],
                "status": "needs_expert_review",
                "rationale": "Independent unresolved medication fixture.",
                "evidence": [{"code": "999"}],
            },
        ],
    }


class Phase5RerankingTest(unittest.TestCase):
    def test_official_internal_split_is_concept_stable(self):
        first = _concept_split("ICD10", "A01", seed=17, validation_percent=20)
        second = _concept_split("ICD10", "A01", seed=17, validation_percent=20)

        self.assertEqual(first, second)
        self.assertIn(first, {"train", "official_train_internal_validation"})

    def test_pair_loader_requires_explicit_official_train_role(self):
        row = {
            "pair_id": "p1",
            "group_id": "g1",
            "dataset_role": "official_train",
            "split": "official_train_internal_validation",
            "vocabulary": "ICD10",
            "mention": "test",
            "candidate_code": "A00",
            "candidate_name": "test",
            "label": 1,
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "pairs.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "forbidden dataset_role"):
                load_pair_rows(path)

            loaded = load_pair_rows(
                path,
                allowed_dataset_roles=frozenset({"official_train"}),
                allowed_splits=frozenset({"official_train_internal_validation"}),
            )

        self.assertEqual(loaded[0]["dataset_role"], "official_train")

    def test_mapper_reranks_non_exact_pool_but_preserves_exact_matches(self):
        class ReverseReranker:
            def __init__(self) -> None:
                self.calls = 0

            def rerank(self, mention, vocabulary, matches):
                self.calls += 1
                return list(reversed(matches))

        reranker = ReverseReranker()
        mapper = CandidateMapper(candidate_reranker=reranker)
        lexical = [
            CandidateMatch("A1", "alpha", "alpha", "category", 0.9, "bm25_lexical"),
            CandidateMatch("A2", "beta", "beta", "category", 0.8, "bm25_lexical"),
        ]
        exact = [
            CandidateMatch("A1", "alpha", "alpha", "category", 1.0, "exact"),
            CandidateMatch("A2", "alpha", "alpha", "category", 1.0, "exact"),
        ]

        self.assertEqual(
            [match.code for match in mapper._rank("query", "ICD10", lexical)],
            ["A2", "A1"],
        )
        self.assertEqual(
            [match.code for match in mapper._rank("alpha", "ICD10", exact)],
            ["A1", "A2"],
        )
        self.assertEqual(reranker.calls, 1)

        rxnorm_only_mapper = CandidateMapper(
            candidate_reranker=reranker,
            reranker_vocabularies=frozenset({"RXNORM"}),
        )
        self.assertEqual(
            [match.code for match in rxnorm_only_mapper._rank("query", "ICD10", lexical)],
            ["A1", "A2"],
        )
        self.assertEqual(reranker.calls, 1)

    def test_transformer_reranker_combines_frozen_scores(self):
        self.assertAlmostEqual(
            TransformerCandidateReranker.combine_scores(0.8, 0.4, 0.5),
            0.6,
        )

    def test_hard_negative_mining_excludes_positive_code(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            index_path = Path(temp_dir) / "icd.sqlite3"
            _build_index(
                index_path,
                "ICD10",
                [
                    ("A10", "Alpha syndrome primary", "alpha syndrome"),
                    ("A11", "Alpha syndrome secondary", "alpha disorder"),
                    ("A12", "Beta syndrome", "beta syndrome disease"),
                ],
            )

            with KnowledgeBaseIndex(index_path) as index:
                negatives = index.mine_hard_negatives(
                    "alpha syndrome",
                    {"A10"},
                    limit=2,
                    min_score=0.0,
                )

            self.assertTrue(negatives)
            self.assertNotIn("A10", {match.code for match in negatives})
            self.assertEqual(negatives, sorted(negatives, key=lambda item: (-item.score, item.code)))
            self.assertTrue(all(match.match_type == "bm25_hard_negative" for match in negatives))

    def test_pair_builder_is_deterministic_and_excludes_dev_concepts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            icd_index = root / "icd.sqlite3"
            rxnorm_index = root / "rxnorm.sqlite3"
            annotations = root / "candidate_annotations.json"
            _build_index(
                icd_index,
                "ICD10",
                [
                    ("A10", "Alpha syndrome primary", "alpha syndrome"),
                    ("A11", "Alpha syndrome secondary", "alpha disorder"),
                    ("A12", "Beta syndrome", "beta syndrome disease"),
                ],
            )
            _build_index(
                rxnorm_index,
                "RXNORM",
                [
                    ("100", "drugx 10 MG Oral Tablet", "drugx ten tablet"),
                    ("200", "drugx 5 MG Oral Tablet", "drugx five tablet"),
                    ("300", "drugy 10 MG Oral Tablet", "drugy ten tablet"),
                ],
            )
            write_json(annotations, _annotations())
            outputs: list[bytes] = []
            for run in (1, 2):
                output = root / f"pairs-{run}.jsonl"
                report = root / f"report-{run}.json"
                result = build_reranker_pair_dataset(
                    icd_index=icd_index,
                    rxnorm_index=rxnorm_index,
                    dev_annotations=annotations,
                    output_path=output,
                    report_path=report,
                    queries_per_vocabulary=3,
                    hard_negatives_per_query=2,
                    hard_negative_min_score=0.0,
                    validation_percent=20,
                    seed=41,
                )
                self.assertGreater(result["query_group_count"], 0)
                outputs.append(output.read_bytes())
            self.assertEqual(outputs[0], outputs[1])

            rows = [json.loads(line) for line in outputs[0].decode("utf-8").splitlines()]
            grouped = Counter(row["group_id"] for row in rows if row["label"] == 1)
            self.assertTrue(all(count == 1 for count in grouped.values()))
            self.assertTrue({0, 1}.issubset({row["label"] for row in rows}))
            self.assertFalse({"Z99", "999"}.intersection(row["candidate_code"] for row in rows))
            self.assertTrue(all(row["dataset_role"] == "synthetic_train" for row in rows))
            validation = validate_phase5_pairs(
                root / "pairs-1.jsonl",
                root / "report-1.json",
                annotations,
            )
            self.assertTrue(validation["valid"])

    def test_pair_builder_rejects_protected_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(ValueError, "protected"):
                build_reranker_pair_dataset(
                    icd_index=root / "missing-icd.sqlite3",
                    rxnorm_index=root / "missing-rx.sqlite3",
                    dev_annotations=root / "missing.json",
                    output_path=root / "manual_holdout_v1" / "pairs.jsonl",
                    report_path=root / "report.json",
                )

    def test_training_loader_rejects_future_candidate_holdout_versions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "candidate_holdout_v2" / "pairs.jsonl"
            path.parent.mkdir()
            path.write_text("{}\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "protected"):
                load_pair_rows(path)

    def test_candidate_holdout_is_sealed_and_training_code_disjoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            icd_index = root / "icd.sqlite3"
            rxnorm_index = root / "rxnorm.sqlite3"
            annotations = root / "candidate_annotations.json"
            training_pairs = root / "training_pairs.jsonl"
            _build_index(
                icd_index,
                "ICD10",
                [
                    ("A10", "Alpha syndrome primary", "alpha primary syndrome"),
                    ("A11", "Alpha syndrome secondary", "alpha secondary syndrome"),
                    ("A12", "Alpha syndrome tertiary", "alpha tertiary syndrome"),
                    ("A13", "Alpha syndrome quaternary", "alpha quaternary syndrome"),
                ],
            )
            _build_index(
                rxnorm_index,
                "RXNORM",
                [
                    ("100", "drugx 10 MG Oral Tablet", "drugx ten oral tablet"),
                    ("200", "drugx 20 MG Oral Tablet", "drugx twenty oral tablet"),
                    ("300", "drugx 30 MG Oral Tablet", "drugx thirty oral tablet"),
                    ("400", "drugx 40 MG Oral Tablet", "drugx forty oral tablet"),
                ],
            )
            write_json(annotations, _annotations())
            training_rows = [
                {
                    "dataset_role": "synthetic_train",
                    "candidate_code": "A10",
                    "positive_code": "A10",
                },
                {
                    "dataset_role": "synthetic_train",
                    "candidate_code": "100",
                    "positive_code": "100",
                },
            ]
            training_pairs.write_text(
                "".join(json.dumps(row) + "\n" for row in training_rows),
                encoding="utf-8",
            )
            holdout_dir = root / "candidate_holdout_v1"

            metadata = build_candidate_holdout(
                icd_index=icd_index,
                rxnorm_index=rxnorm_index,
                training_pairs=training_pairs,
                dev_annotations=annotations,
                output_dir=holdout_dir,
                queries_per_vocabulary=1,
                hard_negatives_per_query=2,
                hard_negative_min_score=0.0,
                seed=17,
            )
            verification = verify_candidate_holdout(holdout_dir)

            self.assertTrue(metadata["sealed"])
            self.assertTrue(verification["valid"])
            rows = [
                json.loads(line)
                for line in (holdout_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            positive_codes = {row["positive_code"] for row in rows if row["label"] == 1}
            self.assertFalse({"A10", "100"}.intersection(positive_codes))
            self.assertTrue(all(row["dataset_role"] == "candidate_holdout" for row in rows))

            with (holdout_dir / "pairs.jsonl").open("a", encoding="utf-8") as handle:
                handle.write("{}\n")
            self.assertFalse(verify_candidate_holdout(holdout_dir)["valid"])

    def test_candidate_holdout_can_only_be_recorded_once(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "candidate_holdout_v1"
            root.mkdir(parents=True)
            pairs = root / "pairs.jsonl"
            metadata = root / "dataset_metadata.json"
            report = Path(temp_dir) / "evaluation.json"
            model_manifest = Path(temp_dir) / "artifact_manifest.json"
            row = {
                "pair_id": "p1",
                "group_id": "g1",
                "dataset_role": "candidate_holdout",
                "split": "sealed_holdout",
                "positive_code": "A1",
                "candidate_code": "A1",
                "label": 1,
            }
            negative = {**row, "pair_id": "n1", "candidate_code": "A2", "label": 0}
            pairs.write_text(
                json.dumps(row) + "\n" + json.dumps(negative) + "\n",
                encoding="utf-8",
            )
            training = Path(temp_dir) / "training.jsonl"
            training.write_text(
                json.dumps(
                    {
                        "dataset_role": "synthetic_train",
                        "candidate_code": "T1",
                        "positive_code": "T1",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            import hashlib

            def digest(path: Path) -> str:
                return hashlib.sha256(path.read_bytes()).hexdigest()

            write_json(
                metadata,
                {
                    "dataset_role": "candidate_holdout",
                    "sealed": True,
                    "pair_count": 2,
                    "query_group_count": 1,
                    "hard_negatives_per_query": 1,
                    "training_reference": {"path": str(training)},
                },
            )
            write_json(
                root / "seal_manifest.json",
                {
                    "seal_version": 1,
                    "opened_for_model_evaluation": False,
                    "files": [
                        {"path": "pairs.jsonl", "size": pairs.stat().st_size, "sha256": digest(pairs)},
                        {
                            "path": "dataset_metadata.json",
                            "size": metadata.stat().st_size,
                            "sha256": digest(metadata),
                        },
                    ],
                },
            )
            write_json(report, {"result": "fixture"})
            write_json(model_manifest, {"manifest_version": 1})

            record_candidate_holdout_evaluation(
                root,
                report_path=report,
                model_manifest_path=model_manifest,
            )

            self.assertTrue(verify_candidate_holdout(root)["opened_for_model_evaluation"])
            with self.assertRaisesRegex(RuntimeError, "already been opened"):
                record_candidate_holdout_evaluation(
                    root,
                    report_path=report,
                    model_manifest_path=model_manifest,
                )

    def test_error_report_separates_incomplete_reference(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            gold_dir = root / "gold"
            pred_dir = root / "pred"
            annotations = root / "candidate_annotations.json"
            gold = [
                {
                    "text": "heldout diagnosis",
                    "type": DIAGNOSIS,
                    "candidates": ["Z99"],
                    "assertions": [],
                    "position": [0, 17],
                },
                {
                    "text": "heldout drug 10 mg",
                    "type": MEDICATION,
                    "candidates": [],
                    "assertions": [],
                    "position": [20, 38],
                },
            ]
            prediction = [dict(entity) for entity in gold]
            prediction[0]["candidates"] = ["Z98", "Z99"]
            prediction[1]["candidates"] = ["999"]
            write_json(gold_dir / "0001.json", gold)
            write_json(pred_dir / "0001.json", prediction)
            write_json(annotations, _annotations())

            report = analyze_candidate_errors(gold_dir, pred_dir, annotations)

            complete = report["complete_reference_occurrences"]
            self.assertEqual(complete["occurrences"], 1)
            self.assertEqual(complete["top_1_accuracy"], 0.0)
            self.assertEqual(complete["top_3_accuracy"], 1.0)
            self.assertEqual(complete["mean_jaccard"], 0.5)
            self.assertEqual(len(report["actionable_errors"]), 1)
            self.assertEqual(len(report["incomplete_reference_diagnostics"]), 1)
            self.assertEqual(
                report["incomplete_reference_diagnostic_taxonomy"],
                {"prediction_against_incomplete_reference": 1},
            )

    def test_lexical_pair_baseline_ranks_clear_positive_first(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "pairs.jsonl"
            common = {
                "dataset_role": "synthetic_train",
                "split": "synthetic_validation",
                "vocabulary": "ICD10",
                "mention": "alpha syndrome",
            }
            rows = [
                {
                    **common,
                    "pair_id": "positive",
                    "group_id": "group-1",
                    "candidate_code": "A10",
                    "candidate_name": "alpha syndrome",
                    "label": 1,
                },
                {
                    **common,
                    "pair_id": "negative",
                    "group_id": "group-1",
                    "candidate_code": "B20",
                    "candidate_name": "unrelated beta condition",
                    "label": 0,
                },
            ]
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )

            report = evaluate_pair_lexical_baseline(path)

            self.assertEqual(report["overall"]["top_1_accuracy"], 1.0)
            self.assertEqual(report["overall"]["mean_reciprocal_rank"], 1.0)
            self.assertEqual(report["by_split"]["synthetic_validation"]["query_groups"], 1)

    def test_score_ablation_selects_model_when_it_fixes_lexical_ranking(self):
        rows = [
            {
                "pair_id": "p1",
                "group_id": "g1",
                "vocabulary": "ICD10",
                "mention": "alpha condition",
                "candidate_code": "A1",
                "candidate_name": "unrelated positive label",
                "label": 1,
            },
            {
                "pair_id": "n1",
                "group_id": "g1",
                "vocabulary": "ICD10",
                "mention": "alpha condition",
                "candidate_code": "A2",
                "candidate_name": "alpha condition",
                "label": 0,
            },
        ]
        scores = {"p1": 0.9, "n1": 0.1}

        summary = summarize_group_scores(rows, scores)
        ablation = evaluate_score_ablation(rows, scores, alpha_grid=[0.0, 0.5, 1.0])

        self.assertEqual(summary["overall"]["top_1_accuracy"], 1.0)
        self.assertEqual(ablation["lexical_only"]["overall"]["top_1_accuracy"], 0.0)
        self.assertEqual(ablation["model_only"]["overall"]["top_1_accuracy"], 1.0)
        self.assertGreater(ablation["selected_hybrid_alpha"], 0.0)


if __name__ == "__main__":
    unittest.main()
