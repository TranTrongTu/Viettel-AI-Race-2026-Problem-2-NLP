"""Offline cross-encoder candidate reranking for the production mapper."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

from clinical_concepts.io import read_json
from clinical_concepts.knowledge_base.retrieval import CandidateMatch, KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


class TransformerCandidateReranker:
    """Rank a small lexical candidate pool with a frozen hybrid score."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 16,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification

        if batch_size < 1:
            raise ValueError("reranker batch_size must be positive")
        root = Path(model_dir)
        metadata = read_json(root / "reranker_metadata.json")
        if not isinstance(metadata, dict):
            raise ValueError("invalid reranker metadata")
        if metadata.get("candidate_holdout_used") is not False:
            raise ValueError("reranker checkpoint selection provenance is unsafe")
        self.alpha = float(metadata["selected_hybrid_alpha"])
        if not 0.0 <= self.alpha <= 1.0:
            raise ValueError("reranker hybrid alpha must be between zero and one")
        self.max_length = int(metadata["max_length"])
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = load_local_fast_tokenizer(root)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            root, local_files_only=True
        ).to(self.device)
        self.model.eval()
        self._cache: dict[tuple[str, str, tuple[tuple[str, str], ...]], list[CandidateMatch]] = {}

    @staticmethod
    def lexical_score(mention: str, candidate_name: str) -> float:
        return KnowledgeBaseIndex._similarity(
            normalize_term(mention), normalize_term(candidate_name)
        )

    @staticmethod
    def combine_scores(model_score: float, lexical_score: float, alpha: float) -> float:
        return alpha * model_score + (1.0 - alpha) * lexical_score

    def rerank(
        self,
        mention: str,
        vocabulary: str,
        matches: Sequence[CandidateMatch],
    ) -> list[CandidateMatch]:
        import torch

        if not matches:
            return []
        key = (
            mention,
            vocabulary,
            tuple((match.code, match.preferred_name) for match in matches),
        )
        cached = self._cache.get(key)
        if cached is not None:
            return list(cached)
        candidates = [f"{vocabulary} | {match.preferred_name}" for match in matches]
        scores: list[float] = []
        with torch.no_grad():
            for start in range(0, len(matches), self.batch_size):
                batch_candidates = candidates[start : start + self.batch_size]
                encoded = self.tokenizer(
                    [mention] * len(batch_candidates),
                    batch_candidates,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {name: value.to(self.device) for name, value in encoded.items()}
                logits = self.model(**inputs).logits
                scores.extend(
                    float(value)
                    for value in torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                )
        reranked = [
            replace(
                match,
                score=self.combine_scores(
                    model_score,
                    self.lexical_score(mention, match.preferred_name),
                    self.alpha,
                ),
                match_type=f"{match.match_type}+cross_encoder_hybrid",
            )
            for match, model_score in zip(matches, scores)
        ]
        reranked.sort(key=lambda match: (-match.score, match.code))
        self._cache[key] = reranked
        return list(reranked)
