"""Entity-type aware ICD-10 and RxNorm candidate mapping."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, Sequence

from clinical_concepts.knowledge_base.retrieval import CandidateMatch, KnowledgeBaseIndex
from clinical_concepts.schema import DIAGNOSIS, MEDICATION

if TYPE_CHECKING:
    from clinical_concepts.entity_extraction.supervised_lexicon import SupervisedEntityLexicon
    from clinical_concepts.reranking.model import TransformerCandidateReranker


class CandidateReranker(Protocol):
    def rerank(
        self,
        mention: str,
        vocabulary: str,
        matches: Sequence[CandidateMatch],
    ) -> list[CandidateMatch]: ...


class CandidateMapper:
    def __init__(
        self,
        *,
        icd10_index: str | Path | None = None,
        rxnorm_index: str | Path | None = None,
        icd10_limit: int = 3,
        rxnorm_limit: int = 2,
        icd10_min_score: float = 0.45,
        rxnorm_min_score: float = 0.5,
        icd10_ambiguity_margin: float = 0.04,
        rxnorm_ambiguity_margin: float = 0.04,
        candidate_reranker: CandidateReranker | None = None,
        reranker_pool_limit: int = 4,
        reranker_vocabularies: frozenset[str] = frozenset({"ICD10", "RXNORM"}),
        supervised_lexicon: SupervisedEntityLexicon | None = None,
    ) -> None:
        self.icd10 = KnowledgeBaseIndex(icd10_index) if icd10_index is not None else None
        self.rxnorm = KnowledgeBaseIndex(rxnorm_index) if rxnorm_index is not None else None
        self.icd10_limit = icd10_limit
        self.rxnorm_limit = rxnorm_limit
        self.icd10_min_score = icd10_min_score
        self.rxnorm_min_score = rxnorm_min_score
        self.icd10_ambiguity_margin = icd10_ambiguity_margin
        self.rxnorm_ambiguity_margin = rxnorm_ambiguity_margin
        self.candidate_reranker = candidate_reranker
        self.reranker_pool_limit = reranker_pool_limit
        self.reranker_vocabularies = reranker_vocabularies
        self.supervised_lexicon = supervised_lexicon
        unknown_vocabularies = reranker_vocabularies - {"ICD10", "RXNORM"}
        if unknown_vocabularies:
            raise ValueError(f"unsupported reranker vocabularies: {sorted(unknown_vocabularies)}")
        if reranker_pool_limit < max(icd10_limit, rxnorm_limit):
            raise ValueError("reranker_pool_limit cannot be smaller than output limits")

    @staticmethod
    def _select_codes(
        matches: Sequence[CandidateMatch],
        ambiguity_margin: float,
        *,
        limit: int | None = None,
    ) -> list[str]:
        if not matches:
            return []
        best_score = matches[0].score
        selected = [
            match.code for match in matches if best_score - match.score <= ambiguity_margin
        ]
        return selected if limit is None else selected[:limit]

    def _rank(
        self,
        mention: str,
        vocabulary: str,
        matches: list[CandidateMatch],
    ) -> list[CandidateMatch]:
        if (
            self.candidate_reranker is None
            or vocabulary not in self.reranker_vocabularies
            or all(
            match.match_type == "exact" for match in matches
            )
        ):
            return matches
        return self.candidate_reranker.rerank(mention, vocabulary, matches)

    def _reranker_enabled(self, vocabulary: str) -> bool:
        return (
            self.candidate_reranker is not None
            and vocabulary in self.reranker_vocabularies
        )

    def _map_icd(self, mention: str) -> list[str]:
        if self.icd10 is None:
            return []
        matches = self.icd10.retrieve(
            mention,
            limit=(
                self.reranker_pool_limit
                if self._reranker_enabled("ICD10")
                else self.icd10_limit
            ),
            min_score=self.icd10_min_score,
        )
        if not matches:
            return []

        lexical_selected = self._select_codes(
            matches[: self.icd10_limit],
            self.icd10_ambiguity_margin,
            limit=self.icd10_limit,
        )
        output_count = max(1, len(lexical_selected))
        matches = self._rank(mention, "ICD10", matches)

        best_code = matches[0].code
        if re.fullmatch(r"[A-Z][0-9]{2}", best_code):
            child_codes = self.icd10.child_codes(best_code)
            if 0 < len(child_codes) <= self.icd10_limit:
                return child_codes
            unspecified = f"{best_code}.9"
            if unspecified in child_codes:
                return [unspecified]

        selected = [match.code for match in matches[:output_count]]
        return [
            code
            for code in selected
            if not any(other.startswith(f"{code}.") for other in selected)
        ]

    def map(self, mention: str, entity_type: str) -> list[str]:
        if self.supervised_lexicon is not None:
            memorized = self.supervised_lexicon.candidates(mention, entity_type)
            if memorized is not None:
                return memorized
        if entity_type == DIAGNOSIS and self.icd10 is not None:
            return self._map_icd(mention)
        if entity_type == MEDICATION and self.rxnorm is not None:
            matches = self.rxnorm.retrieve(
                mention,
                limit=(
                    self.reranker_pool_limit
                    if self._reranker_enabled("RXNORM")
                    else self.rxnorm_limit
                ),
                min_score=self.rxnorm_min_score,
            )
            lexical_selected = self._select_codes(
                matches[: self.rxnorm_limit],
                self.rxnorm_ambiguity_margin,
                limit=self.rxnorm_limit,
            )
            output_count = max(1, len(lexical_selected)) if matches else 0
            ranked = self._rank(mention, "RXNORM", matches)
            return [match.code for match in ranked[:output_count]]
        return []

    def close(self) -> None:
        if self.icd10 is not None:
            self.icd10.close()
        if self.rxnorm is not None:
            self.rxnorm.close()

    def __enter__(self) -> "CandidateMapper":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
