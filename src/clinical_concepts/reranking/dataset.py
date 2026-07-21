"""Leakage-safe KB alias pairs and lexical hard negatives for Phase 5."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from clinical_concepts.evaluation.candidate_annotations import (
    load_candidate_annotation_set,
)
from clinical_concepts.io import write_json
from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import DIAGNOSIS, MEDICATION


PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_v1",
        "manual_holdout_review_v1",
        "candidate_holdout_v1",
    }
)


@dataclass(frozen=True, slots=True)
class AliasSeed:
    vocabulary: str
    code: str
    preferred_name: str
    concept_type: str
    mention: str
    normalized_mention: str
    language: str
    term_type: str
    source: str


@dataclass(frozen=True, slots=True)
class RerankerPair:
    pair_id: str
    group_id: str
    dataset_role: str
    split: str
    vocabulary: str
    entity_type: str
    mention: str
    normalized_mention: str
    positive_code: str
    candidate_code: str
    candidate_name: str
    candidate_type: str
    label: int
    retrieval_rank: int
    retrieval_score: float
    match_type: str
    mention_language: str
    mention_term_type: str
    mention_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_boundary(path: str | Path) -> None:
    parts = tuple(part.casefold() for part in Path(path).parts)
    protected = set(PROTECTED_PATH_PARTS.intersection(parts))
    protected.update(part for part in parts if "candidate_holdout" in part)
    if protected:
        raise ValueError(f"refusing protected Phase 5 data path: {sorted(protected)}")


def _load_dev_exclusions(
    annotations_path: str | Path,
) -> tuple[frozenset[str], frozenset[str], dict[str, Any]]:
    _validate_boundary(annotations_path)
    annotation_set = load_candidate_annotation_set(annotations_path)
    codes = frozenset(
        code
        for annotation in annotation_set.annotations
        for code in annotation.candidates
    )
    mentions = frozenset(
        normalize_term(annotation.text) for annotation in annotation_set.annotations
    )
    digest_input = "\n".join(
        [*(f"code:{code}" for code in sorted(codes)), *(f"mention:{item}" for item in sorted(mentions))]
    )
    return codes, mentions, {
        "dataset_role": annotation_set.dataset_role,
        "annotation_version": annotation_set.metadata.get("annotation_version"),
        "excluded_code_count": len(codes),
        "excluded_mention_count": len(mentions),
        "exclusion_sha256": hashlib.sha256(digest_input.encode("utf-8")).hexdigest(),
        "annotation_file_sha256": _sha256_file(annotations_path),
    }


def _iter_alias_seeds(
    index: KnowledgeBaseIndex,
    *,
    excluded_codes: frozenset[str],
    excluded_mentions: frozenset[str],
) -> Iterable[AliasSeed]:
    vocabulary = str(index.metadata.get("vocabulary", ""))
    rows = index.connection.execute(
        """
        SELECT c.code, c.preferred_name, c.concept_type,
               a.alias, a.normalized_alias, a.language, a.term_type, a.source
        FROM aliases a
        JOIN concepts c ON c.id = a.concept_id
        ORDER BY c.code, a.is_preferred, a.id
        """
    )
    selected_codes: set[str] = set()
    for row in rows:
        code = str(row["code"])
        if code in selected_codes or code in excluded_codes:
            continue
        normalized = str(row["normalized_alias"])
        if normalized in excluded_mentions:
            continue
        if normalized == normalize_term(str(row["preferred_name"])):
            continue
        if len(normalized) < 4 or len(normalized) > 240:
            continue
        selected_codes.add(code)
        yield AliasSeed(
            vocabulary=vocabulary,
            code=code,
            preferred_name=str(row["preferred_name"]),
            concept_type=str(row["concept_type"]),
            mention=str(row["alias"]),
            normalized_mention=normalized,
            language=str(row["language"]),
            term_type=str(row["term_type"]),
            source=str(row["source"]),
        )


def _reservoir_alias_seeds(
    index: KnowledgeBaseIndex,
    *,
    excluded_codes: frozenset[str],
    excluded_mentions: frozenset[str],
    maximum: int,
    seed: int,
) -> tuple[list[AliasSeed], int]:
    if maximum < 1:
        raise ValueError("maximum query count must be positive")
    rng = random.Random(seed)
    reservoir: list[AliasSeed] = []
    eligible = 0
    for alias_seed in _iter_alias_seeds(
        index,
        excluded_codes=excluded_codes,
        excluded_mentions=excluded_mentions,
    ):
        eligible += 1
        if len(reservoir) < maximum:
            reservoir.append(alias_seed)
            continue
        replacement = rng.randrange(eligible)
        if replacement < maximum:
            reservoir[replacement] = alias_seed
    reservoir.sort(key=lambda item: (item.vocabulary, item.code, item.normalized_mention))
    return reservoir, eligible


def _split_for(seed: AliasSeed, *, random_seed: int, validation_percent: int) -> str:
    digest = hashlib.sha256(
        f"{random_seed}:{seed.vocabulary}:{seed.code}".encode("utf-8")
    ).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "synthetic_validation" if bucket < validation_percent else "train"


def _group_id(seed: AliasSeed) -> str:
    digest = hashlib.sha256(
        f"{seed.vocabulary}\0{seed.code}\0{seed.normalized_mention}".encode("utf-8")
    ).hexdigest()[:20]
    return f"{seed.vocabulary.casefold()}:{digest}"


def _pair(
    seed: AliasSeed,
    *,
    dataset_role: str = "synthetic_train",
    split: str,
    candidate_code: str,
    candidate_name: str,
    candidate_type: str,
    label: int,
    retrieval_rank: int,
    retrieval_score: float,
    match_type: str,
) -> RerankerPair:
    group_id = _group_id(seed)
    pair_digest = hashlib.sha256(
        f"{group_id}\0{candidate_code}\0{label}".encode("utf-8")
    ).hexdigest()[:16]
    entity_type = DIAGNOSIS if seed.vocabulary == "ICD10" else MEDICATION
    return RerankerPair(
        pair_id=f"{group_id}:{pair_digest}",
        group_id=group_id,
        dataset_role=dataset_role,
        split=split,
        vocabulary=seed.vocabulary,
        entity_type=entity_type,
        mention=seed.mention,
        normalized_mention=seed.normalized_mention,
        positive_code=seed.code,
        candidate_code=candidate_code,
        candidate_name=candidate_name,
        candidate_type=candidate_type,
        label=label,
        retrieval_rank=retrieval_rank,
        retrieval_score=round(float(retrieval_score), 8),
        match_type=match_type,
        mention_language=seed.language,
        mention_term_type=seed.term_type,
        mention_source=seed.source,
    )


def build_reranker_pair_dataset(
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    dev_annotations: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    queries_per_vocabulary: int = 600,
    hard_negatives_per_query: int = 3,
    hard_negative_min_score: float = 0.05,
    validation_percent: int = 10,
    seed: int = 20260721,
    force: bool = False,
) -> dict[str, Any]:
    for path in (icd_index, rxnorm_index, dev_annotations, output_path, report_path):
        _validate_boundary(path)
    if hard_negatives_per_query < 1:
        raise ValueError("hard_negatives_per_query must be positive")
    if not 1 <= validation_percent <= 50:
        raise ValueError("validation_percent must be between 1 and 50")
    target = Path(output_path)
    report_target = Path(report_path)
    if (target.exists() or report_target.exists()) and not force:
        raise FileExistsError("Phase 5 artifacts already exist; pass force=True to replace them")

    excluded_codes, excluded_mentions, exclusion_report = _load_dev_exclusions(dev_annotations)
    pairs: list[RerankerPair] = []
    vocabulary_reports: dict[str, dict[str, Any]] = {}
    skip_counts: Counter[str] = Counter()
    score_values: list[float] = []
    index_specs = (("ICD10", Path(icd_index)), ("RXNORM", Path(rxnorm_index)))
    for vocabulary_index, (expected_vocabulary, index_path) in enumerate(index_specs):
        with KnowledgeBaseIndex(index_path) as index:
            vocabulary = str(index.metadata.get("vocabulary", ""))
            if vocabulary != expected_vocabulary:
                raise ValueError(
                    f"{index_path} has vocabulary {vocabulary!r}, expected {expected_vocabulary!r}"
                )
            seeds, eligible_count = _reservoir_alias_seeds(
                index,
                excluded_codes=excluded_codes,
                excluded_mentions=excluded_mentions,
                maximum=queries_per_vocabulary,
                seed=seed + vocabulary_index * 1009,
            )
            mined_groups = 0
            for alias_seed in seeds:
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
                    set(excluded_codes) | {alias_seed.code},
                    limit=hard_negatives_per_query,
                    min_score=hard_negative_min_score,
                )
                if not negatives:
                    skip_counts["no_hard_negative"] += 1
                    continue
                split = _split_for(
                    alias_seed,
                    random_seed=seed,
                    validation_percent=validation_percent,
                )
                pairs.append(
                    _pair(
                        alias_seed,
                        split=split,
                        candidate_code=alias_seed.code,
                        candidate_name=alias_seed.preferred_name,
                        candidate_type=alias_seed.concept_type,
                        label=1,
                        retrieval_rank=0,
                        retrieval_score=1.0,
                        match_type="kb_alias_positive",
                    )
                )
                for rank, negative in enumerate(negatives, start=1):
                    score_values.append(negative.score)
                    pairs.append(
                        _pair(
                            alias_seed,
                            split=split,
                            candidate_code=negative.code,
                            candidate_name=negative.preferred_name,
                            candidate_type=negative.concept_type,
                            label=0,
                            retrieval_rank=rank,
                            retrieval_score=negative.score,
                            match_type=negative.match_type,
                        )
                    )
                mined_groups += 1
            vocabulary_reports[vocabulary] = {
                "index_path": str(index_path).replace("\\", "/"),
                "index_sha256": _sha256_file(index_path),
                "schema_version": index.metadata.get("schema_version"),
                "eligible_unique_concepts": eligible_count,
                "sampled_queries": len(seeds),
                "mined_query_groups": mined_groups,
            }

    if not pairs:
        raise ValueError("hard-negative mining produced no reranker pairs")
    pairs.sort(
        key=lambda item: (
            item.vocabulary,
            item.split,
            item.group_id,
            -item.label,
            item.retrieval_rank,
            item.candidate_code,
        )
    )
    pair_ids = [pair.pair_id for pair in pairs]
    if len(pair_ids) != len(set(pair_ids)):
        raise RuntimeError("reranker pair ids are not unique")
    if any(pair.candidate_code in excluded_codes for pair in pairs):
        raise RuntimeError("dev holdout code leaked into Phase 5 pairs")
    if any(pair.normalized_mention in excluded_mentions for pair in pairs):
        raise RuntimeError("dev holdout mention leaked into Phase 5 pairs")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(pair.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            for pair in pairs
        ),
        encoding="utf-8",
    )
    label_counts = Counter(str(pair.label) for pair in pairs)
    split_counts = Counter(pair.split for pair in pairs)
    vocabulary_pair_counts = Counter(pair.vocabulary for pair in pairs)
    group_counts = Counter(pair.vocabulary for pair in pairs if pair.label == 1)
    report: dict[str, Any] = {
        "artifact_version": 1,
        "dataset_role": "synthetic_train",
        "source_provenance": "locked_icd10_rxnorm_aliases_and_lexical_hard_negatives",
        "public_test_used": False,
        "shadow_private_used": False,
        "manual_holdout_used": False,
        "dev_used_for_training": False,
        "dev_usage": "concept_and_mention_exclusion_only",
        "seed": seed,
        "queries_per_vocabulary": queries_per_vocabulary,
        "hard_negatives_per_query": hard_negatives_per_query,
        "hard_negative_min_score": hard_negative_min_score,
        "validation_percent": validation_percent,
        "output_path": str(target).replace("\\", "/"),
        "output_sha256": _sha256_file(target),
        "pair_count": len(pairs),
        "query_group_count": sum(group_counts.values()),
        "label_counts": dict(sorted(label_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "vocabulary_pair_counts": dict(sorted(vocabulary_pair_counts.items())),
        "vocabulary_group_counts": dict(sorted(group_counts.items())),
        "hard_negative_score": {
            "minimum": min(score_values) if score_values else 0.0,
            "maximum": max(score_values) if score_values else 0.0,
            "mean": sum(score_values) / len(score_values) if score_values else 0.0,
        },
        "skip_counts": dict(sorted(skip_counts.items())),
        "dev_exclusion": exclusion_report,
        "knowledge_bases": vocabulary_reports,
    }
    write_json(report_target, report)
    return report
