"""Build and verify a sealed, concept-disjoint Phase 5 candidate holdout."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.reranking.dataset import (
    _load_dev_exclusions,
    _pair,
    _reservoir_alias_seeds,
)


HOLDOUT_ROLE = "candidate_holdout"
HOLDOUT_SPLIT = "sealed_holdout"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_holdout_path(path: str | Path) -> None:
    if not any("candidate_holdout" in part.casefold() for part in Path(path).parts):
        raise ValueError("candidate holdout artifacts must stay in a candidate_holdout directory")


def _load_training_codes(path: str | Path) -> tuple[frozenset[str], frozenset[str], int]:
    source = Path(path)
    all_codes: set[str] = set()
    positive_codes: set[str] = set()
    rows = 0
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("dataset_role") != "synthetic_train":
            raise ValueError(f"{source}:{line_number} is not a synthetic training pair")
        all_codes.add(str(row["candidate_code"]))
        positive_codes.add(str(row["positive_code"]))
        rows += 1
    if not rows:
        raise ValueError("training pair artifact is empty")
    return frozenset(all_codes), frozenset(positive_codes), rows


def build_candidate_holdout(
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    training_pairs: str | Path,
    dev_annotations: str | Path,
    output_dir: str | Path,
    queries_per_vocabulary: int = 150,
    hard_negatives_per_query: int = 3,
    hard_negative_min_score: float = 0.05,
    seed: int = 20260722,
    force: bool = False,
) -> dict[str, Any]:
    """Create a KB-derived holdout whose positives never occurred in training pairs."""

    if queries_per_vocabulary < 1:
        raise ValueError("queries_per_vocabulary must be positive")
    if hard_negatives_per_query < 1:
        raise ValueError("hard_negatives_per_query must be positive")
    root = Path(output_dir)
    _require_holdout_path(root)
    pairs_path = root / "pairs.jsonl"
    metadata_path = root / "dataset_metadata.json"
    seal_path = root / "seal_manifest.json"
    existing = [path for path in (pairs_path, metadata_path, seal_path) if path.exists()]
    if existing and not force:
        raise FileExistsError("candidate holdout already exists; pass force=True to replace it")

    training_all_codes, training_positive_codes, training_row_count = _load_training_codes(
        training_pairs
    )
    dev_codes, dev_mentions, dev_report = _load_dev_exclusions(dev_annotations)
    excluded_positive_codes = frozenset(training_all_codes | dev_codes)
    rows: list[dict[str, Any]] = []
    vocabulary_reports: dict[str, dict[str, Any]] = {}
    skip_counts: Counter[str] = Counter()
    for vocabulary_index, (expected_vocabulary, index_path) in enumerate(
        (("ICD10", Path(icd_index)), ("RXNORM", Path(rxnorm_index)))
    ):
        with KnowledgeBaseIndex(index_path) as index:
            vocabulary = str(index.metadata.get("vocabulary", ""))
            if vocabulary != expected_vocabulary:
                raise ValueError(
                    f"{index_path} has vocabulary {vocabulary!r}, expected {expected_vocabulary!r}"
                )
            seeds, eligible_count = _reservoir_alias_seeds(
                index,
                excluded_codes=excluded_positive_codes,
                excluded_mentions=dev_mentions,
                maximum=max(queries_per_vocabulary * 3, queries_per_vocabulary + 20),
                seed=seed + vocabulary_index * 1009,
            )
            successful = 0
            for alias_seed in seeds:
                if successful >= queries_per_vocabulary:
                    break
                exact_code_count = int(
                    index.connection.execute(
                        "SELECT COUNT(DISTINCT c.code) FROM aliases a "
                        "JOIN concepts c ON c.id = a.concept_id "
                        "WHERE a.normalized_alias = ?",
                        (alias_seed.normalized_mention,),
                    ).fetchone()[0]
                )
                if exact_code_count != 1:
                    skip_counts["ambiguous_positive_alias"] += 1
                    continue
                negatives = index.mine_hard_negatives(
                    alias_seed.mention,
                    set(dev_codes) | {alias_seed.code},
                    limit=hard_negatives_per_query,
                    min_score=hard_negative_min_score,
                )
                if not negatives:
                    skip_counts["no_hard_negative"] += 1
                    continue
                rows.append(
                    _pair(
                        alias_seed,
                        dataset_role=HOLDOUT_ROLE,
                        split=HOLDOUT_SPLIT,
                        candidate_code=alias_seed.code,
                        candidate_name=alias_seed.preferred_name,
                        candidate_type=alias_seed.concept_type,
                        label=1,
                        retrieval_rank=0,
                        retrieval_score=1.0,
                        match_type="kb_alias_positive",
                    ).to_dict()
                )
                for rank, negative in enumerate(negatives, 1):
                    rows.append(
                        _pair(
                            alias_seed,
                            dataset_role=HOLDOUT_ROLE,
                            split=HOLDOUT_SPLIT,
                            candidate_code=negative.code,
                            candidate_name=negative.preferred_name,
                            candidate_type=negative.concept_type,
                            label=0,
                            retrieval_rank=rank,
                            retrieval_score=negative.score,
                            match_type=negative.match_type,
                        ).to_dict()
                    )
                successful += 1
            vocabulary_reports[vocabulary] = {
                "index_path": str(index_path).replace("\\", "/"),
                "index_sha256": _sha256(index_path),
                "eligible_unique_concepts": eligible_count,
                "sampled_seed_count": len(seeds),
                "query_group_count": successful,
            }

    if not rows:
        raise ValueError("candidate holdout mining produced no rows")
    rows.sort(
        key=lambda row: (
            str(row["vocabulary"]),
            str(row["group_id"]),
            -int(row["label"]),
            int(row["retrieval_rank"]),
            str(row["candidate_code"]),
        )
    )
    positive_codes = {str(row["positive_code"]) for row in rows if row["label"] == 1}
    overlap = positive_codes & training_all_codes
    if overlap:
        raise RuntimeError(f"holdout positive codes leaked from training pairs: {sorted(overlap)[:3]}")

    root.mkdir(parents=True, exist_ok=True)
    pairs_path.write_text(
        "".join(
            json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    label_counts = Counter(str(row["label"]) for row in rows)
    vocabulary_group_counts = Counter(
        str(row["vocabulary"]) for row in rows if row["label"] == 1
    )
    metadata: dict[str, Any] = {
        "artifact_version": 1,
        "dataset_role": HOLDOUT_ROLE,
        "split": HOLDOUT_SPLIT,
        "sealed": True,
        "source_provenance": "locked_kb_aliases_with_training_and_dev_concept_exclusion",
        "limitations": "KB-derived synthetic holdout; not evidence of clinical paraphrase generalization",
        "public_test_used": False,
        "shadow_private_used": False,
        "manual_holdout_used": False,
        "model_predictions_used": False,
        "seed": seed,
        "queries_per_vocabulary": queries_per_vocabulary,
        "hard_negatives_per_query": hard_negatives_per_query,
        "hard_negative_min_score": hard_negative_min_score,
        "pair_count": len(rows),
        "query_group_count": sum(vocabulary_group_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
        "vocabulary_group_counts": dict(sorted(vocabulary_group_counts.items())),
        "skip_counts": dict(sorted(skip_counts.items())),
        "pairs_path": str(pairs_path).replace("\\", "/"),
        "pairs_sha256": _sha256(pairs_path),
        "training_reference": {
            "path": str(Path(training_pairs)).replace("\\", "/"),
            "sha256": _sha256(training_pairs),
            "row_count": training_row_count,
            "candidate_code_count": len(training_all_codes),
            "positive_code_count": len(training_positive_codes),
            "positive_code_overlap": 0,
        },
        "dev_exclusion": dev_report,
        "knowledge_bases": vocabulary_reports,
    }
    write_json(metadata_path, metadata)
    seal = {
        "seal_version": 1,
        "dataset_role": HOLDOUT_ROLE,
        "opened_for_model_evaluation": False,
        "files": [
            {"path": "pairs.jsonl", "sha256": _sha256(pairs_path), "size": pairs_path.stat().st_size},
            {
                "path": "dataset_metadata.json",
                "sha256": _sha256(metadata_path),
                "size": metadata_path.stat().st_size,
            },
        ],
    }
    write_json(seal_path, seal)
    return metadata


def verify_candidate_holdout(output_dir: str | Path) -> dict[str, Any]:
    root = Path(output_dir)
    _require_holdout_path(root)
    metadata = read_json(root / "dataset_metadata.json")
    seal = read_json(root / "seal_manifest.json")
    if not isinstance(metadata, dict) or metadata.get("dataset_role") != HOLDOUT_ROLE:
        raise ValueError("invalid candidate holdout metadata")
    if not isinstance(seal, dict) or seal.get("seal_version") != 1:
        raise ValueError("invalid candidate holdout seal")
    issues: list[str] = []
    for entry in seal.get("files", []):
        path = root / str(entry["path"])
        if not path.is_file():
            issues.append(f"missing file: {entry['path']}")
            continue
        if path.stat().st_size != entry.get("size"):
            issues.append(f"size mismatch: {entry['path']}")
        if _sha256(path) != entry.get("sha256"):
            issues.append(f"sha256 mismatch: {entry['path']}")
    pairs_path = root / "pairs.jsonl"
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pair_ids: set[str] = set()
    if pairs_path.is_file():
        for line_number, line in enumerate(pairs_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                issues.append(f"invalid JSON at line {line_number}")
                continue
            required = {
                "pair_id",
                "group_id",
                "dataset_role",
                "split",
                "positive_code",
                "candidate_code",
                "label",
            }
            if not isinstance(row, dict) or not required.issubset(row):
                issues.append(f"missing required fields at line {line_number}")
                continue
            if row.get("dataset_role") != HOLDOUT_ROLE or row.get("split") != HOLDOUT_SPLIT:
                issues.append(f"invalid role or split at line {line_number}")
            pair_id = str(row.get("pair_id", ""))
            if pair_id in pair_ids:
                issues.append(f"duplicate pair id: {pair_id}")
            pair_ids.add(pair_id)
            groups[str(row.get("group_id", ""))].append(row)
    maximum_negatives = int(metadata.get("hard_negatives_per_query", 0))
    for group_id, group in groups.items():
        positives = [row for row in group if row.get("label") == 1]
        negatives = [row for row in group if row.get("label") == 0]
        if len(positives) != 1 or not 1 <= len(negatives) <= maximum_negatives:
            issues.append(f"invalid group composition: {group_id}")
            continue
        if positives[0].get("candidate_code") != positives[0].get("positive_code"):
            issues.append(f"positive code mismatch: {group_id}")
        if any(row.get("candidate_code") == positives[0].get("positive_code") for row in negatives):
            issues.append(f"false negative: {group_id}")
    if len(pair_ids) != metadata.get("pair_count"):
        issues.append("pair count mismatch")
    if len(groups) != metadata.get("query_group_count"):
        issues.append("query group count mismatch")
    training_path = Path(str(metadata.get("training_reference", {}).get("path", "")))
    if training_path.is_file():
        training_all_codes, _, _ = _load_training_codes(training_path)
        holdout_positive_codes = {
            str(row["positive_code"])
            for group in groups.values()
            for row in group
            if row.get("label") == 1
        }
        leaked = sorted(training_all_codes & holdout_positive_codes)
        if leaked:
            issues.append(f"training code overlap: {leaked[:3]}")
    else:
        issues.append("training reference is unavailable")
    return {
        "valid": not issues,
        "sealed": bool(metadata.get("sealed")),
        "opened_for_model_evaluation": bool(seal.get("opened_for_model_evaluation")),
        "pair_count": len(pair_ids),
        "query_group_count": len(groups),
        "issues": issues,
    }


def load_candidate_holdout_rows(output_dir: str | Path) -> list[dict[str, Any]]:
    verification = verify_candidate_holdout(output_dir)
    if not verification["valid"]:
        raise ValueError(f"candidate holdout seal is invalid: {verification['issues']}")
    rows = [
        json.loads(line)
        for line in (Path(output_dir) / "pairs.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("candidate holdout contains no pairs")
    return rows


def record_candidate_holdout_evaluation(
    output_dir: str | Path,
    *,
    report_path: str | Path,
    model_manifest_path: str | Path,
) -> dict[str, Any]:
    """Mark the sealed holdout as opened after a frozen evaluation report exists."""

    root = Path(output_dir)
    verification = verify_candidate_holdout(root)
    if not verification["valid"]:
        raise ValueError(f"cannot open invalid candidate holdout: {verification['issues']}")
    if verification["opened_for_model_evaluation"]:
        raise RuntimeError("candidate holdout has already been opened for model evaluation")
    report = Path(report_path)
    model_manifest = Path(model_manifest_path)
    if not report.is_file() or not model_manifest.is_file():
        raise FileNotFoundError("evaluation report and frozen model manifest are required")
    seal_path = root / "seal_manifest.json"
    seal = read_json(seal_path)
    if not isinstance(seal, dict):
        raise ValueError("invalid candidate holdout seal")
    seal.update(
        {
            "opened_for_model_evaluation": True,
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
            "evaluation_report": {
                "path": str(report).replace("\\", "/"),
                "sha256": _sha256(report),
            },
            "frozen_model_manifest": {
                "path": str(model_manifest).replace("\\", "/"),
                "sha256": _sha256(model_manifest),
            },
        }
    )
    write_json(seal_path, seal)
    return seal
