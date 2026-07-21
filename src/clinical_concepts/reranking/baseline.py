"""Deterministic lexical baseline over Phase 5 candidate pair groups."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.reranking.dataset import PROTECTED_PATH_PARTS


def _validate_boundary(path: str | Path) -> None:
    parts = tuple(part.casefold() for part in Path(path).parts)
    protected = set(PROTECTED_PATH_PARTS.intersection(parts))
    protected.update(part for part in parts if "candidate_holdout" in part)
    if protected:
        raise ValueError(f"refusing protected Phase 5 baseline path: {sorted(protected)}")


def load_pair_rows(
    path: str | Path,
    *,
    allowed_dataset_roles: frozenset[str] = frozenset({"synthetic_train"}),
    allowed_splits: frozenset[str] = frozenset({"train", "synthetic_validation"}),
) -> list[dict[str, Any]]:
    _validate_boundary(path)
    source = Path(path)
    rows: list[dict[str, Any]] = []
    required = {
        "pair_id",
        "group_id",
        "dataset_role",
        "split",
        "vocabulary",
        "mention",
        "candidate_code",
        "candidate_name",
        "label",
    }
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{line_number} must contain one object")
        missing = sorted(required - set(row))
        if missing:
            raise ValueError(f"{source}:{line_number} missing fields {missing}")
        if row["dataset_role"] not in allowed_dataset_roles:
            raise ValueError(f"{source}:{line_number} has forbidden dataset_role")
        if row["split"] not in allowed_splits:
            raise ValueError(f"{source}:{line_number} has invalid split")
        if row["label"] not in {0, 1}:
            raise ValueError(f"{source}:{line_number} has invalid label")
        rows.append(row)
    if not rows:
        raise ValueError(f"no Phase 5 pair rows found in {source}")
    if len({str(row["pair_id"]) for row in rows}) != len(rows):
        raise ValueError("Phase 5 pair ids must be unique")
    return rows


def lexical_pair_score(mention: str, candidate_name: str) -> float:
    return KnowledgeBaseIndex._similarity(
        normalize_term(mention),
        normalize_term(candidate_name),
    )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _summarize(groups: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "query_groups": len(groups),
        "top_1_accuracy": _mean(float(group["positive_rank"] <= 1) for group in groups),
        "top_3_accuracy": _mean(float(group["positive_rank"] <= 3) for group in groups),
        "mean_reciprocal_rank": _mean(1.0 / group["positive_rank"] for group in groups),
        "pairwise_accuracy": _mean(float(group["pairwise_accuracy"]) for group in groups),
        "mean_positive_margin": _mean(float(group["positive_margin"]) for group in groups),
    }


def evaluate_pair_lexical_baseline(path: str | Path) -> dict[str, Any]:
    rows = load_pair_rows(path)
    grouped_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped_rows[str(row["group_id"])].append(row)
    group_results: list[dict[str, Any]] = []
    for group_id, group in sorted(grouped_rows.items()):
        positives = [row for row in group if row["label"] == 1]
        negatives = [row for row in group if row["label"] == 0]
        if len(positives) != 1 or not negatives:
            raise ValueError(
                f"group {group_id} requires exactly one positive and at least one negative"
            )
        scored = [
            (
                lexical_pair_score(str(row["mention"]), str(row["candidate_name"])),
                str(row["candidate_code"]),
                row,
            )
            for row in group
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        positive = positives[0]
        positive_score = lexical_pair_score(
            str(positive["mention"]), str(positive["candidate_name"])
        )
        positive_rank = next(
            rank
            for rank, (_, _, row) in enumerate(scored, start=1)
            if row["label"] == 1
        )
        negative_scores = [
            lexical_pair_score(str(row["mention"]), str(row["candidate_name"]))
            for row in negatives
        ]
        pairwise = _mean(
            1.0 if positive_score > score else 0.5 if positive_score == score else 0.0
            for score in negative_scores
        )
        group_results.append(
            {
                "group_id": group_id,
                "split": positive["split"],
                "vocabulary": positive["vocabulary"],
                "positive_rank": positive_rank,
                "positive_score": positive_score,
                "hardest_negative_score": max(negative_scores),
                "positive_margin": positive_score - max(negative_scores),
                "pairwise_accuracy": pairwise,
            }
        )

    return {
        "artifact_version": 1,
        "dataset_role": "synthetic_train",
        "scorer": "normalized_token_sequence_similarity_v1",
        "pair_path": str(Path(path)).replace("\\", "/"),
        "overall": _summarize(group_results),
        "by_split": {
            split: _summarize(
                [group for group in group_results if group["split"] == split]
            )
            for split in ("train", "synthetic_validation")
        },
        "by_vocabulary": {
            vocabulary: _summarize(
                [group for group in group_results if group["vocabulary"] == vocabulary]
            )
            for vocabulary in sorted({str(group["vocabulary"]) for group in group_results})
        },
        "non_top1_groups": [
            group for group in group_results if group["positive_rank"] > 1
        ],
    }
