"""Approximate local scorer for the four competition metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.evaluation.matching import match_entities
from clinical_concepts.schema import ASSERTION_ENTITY_TYPES, CANDIDATE_ENTITY_TYPES


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    text_score: float
    assertions_score: float
    candidates_score: float
    final_score: float
    gold_entities: int
    predicted_entities: int
    matched_entities: int
    text_weight: float
    assertions_weight: float
    candidates_weight: float
    file_count: int = 1

    def to_dict(self) -> dict[str, float | int]:
        return {
            "text_score": self.text_score,
            "assertions_score": self.assertions_score,
            "candidates_score": self.candidates_score,
            "final_score": self.final_score,
            "gold_entities": self.gold_entities,
            "predicted_entities": self.predicted_entities,
            "matched_entities": self.matched_entities,
            "text_weight": self.text_weight,
            "assertions_weight": self.assertions_weight,
            "candidates_weight": self.candidates_weight,
            "file_count": self.file_count,
        }


def _field_values(entity: dict[str, Any], field: str) -> list[str]:
    value = entity.get(field, [])
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _safe_average(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 1.0


def score_record(
    gold_entities: list[dict[str, Any]],
    predicted_entities: list[dict[str, Any]],
    *,
    assertion_entity_types: frozenset[str] = ASSERTION_ENTITY_TYPES,
) -> ScoreBreakdown:
    """Score one document after temporary one-to-one entity matching."""

    if not isinstance(gold_entities, list) or not isinstance(predicted_entities, list):
        raise TypeError("gold and prediction values must be lists")

    matches = match_entities(gold_entities, predicted_entities)
    text_weight = float(max(len(gold_entities), len(predicted_entities)))
    text_numerator = sum(match.text_score for match in matches)
    text_score = _safe_average(text_numerator, text_weight)

    assertion_gold = {
        index
        for index, entity in enumerate(gold_entities)
        if entity.get("type") in assertion_entity_types
    }
    assertion_predictions = {
        index
        for index, entity in enumerate(predicted_entities)
        if entity.get("type") in assertion_entity_types
    }
    assertions_weight = float(max(len(assertion_gold), len(assertion_predictions)))
    assertions_numerator = 0.0
    for match in matches:
        if match.gold_index not in assertion_gold:
            continue
        assertions_numerator += jaccard_similarity(
            _field_values(gold_entities[match.gold_index], "assertions"),
            _field_values(predicted_entities[match.prediction_index], "assertions"),
        )
    assertions_score = _safe_average(assertions_numerator, assertions_weight)

    matched_predictions: set[int] = set()
    candidates_numerator = 0.0
    candidates_weight = 0.0
    matches_by_gold = {match.gold_index: match for match in matches}
    for gold_index, gold in enumerate(gold_entities):
        if gold.get("type") not in CANDIDATE_ENTITY_TYPES:
            continue
        gold_candidates = _field_values(gold, "candidates")
        weight = float(len(set(gold_candidates)) + 1)
        candidates_weight += weight
        match = matches_by_gold.get(gold_index)
        if match is None:
            continue
        matched_predictions.add(match.prediction_index)
        predicted_candidates = _field_values(
            predicted_entities[match.prediction_index], "candidates"
        )
        candidates_numerator += weight * jaccard_similarity(
            gold_candidates,
            predicted_candidates,
        )

    for prediction_index, prediction in enumerate(predicted_entities):
        if prediction.get("type") not in CANDIDATE_ENTITY_TYPES:
            continue
        if prediction_index not in matched_predictions:
            candidates_weight += 1.0

    candidates_score = _safe_average(candidates_numerator, candidates_weight)
    final_score = 0.3 * text_score + 0.3 * assertions_score + 0.4 * candidates_score

    return ScoreBreakdown(
        text_score=text_score,
        assertions_score=assertions_score,
        candidates_score=candidates_score,
        final_score=final_score,
        gold_entities=len(gold_entities),
        predicted_entities=len(predicted_entities),
        matched_entities=len(matches),
        text_weight=text_weight,
        assertions_weight=assertions_weight,
        candidates_weight=candidates_weight,
    )


def score_corpus(
    records: Iterable[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    *,
    assertion_entity_types: frozenset[str] = ASSERTION_ENTITY_TYPES,
) -> ScoreBreakdown:
    """Micro-average component scores across documents without cross-file matching."""

    scores = [
        score_record(
            gold,
            prediction,
            assertion_entity_types=assertion_entity_types,
        )
        for gold, prediction in records
    ]
    if not scores:
        raise ValueError("cannot score an empty corpus")

    text_weight = sum(score.text_weight for score in scores)
    assertions_weight = sum(score.assertions_weight for score in scores)
    candidates_weight = sum(score.candidates_weight for score in scores)
    text_score = _safe_average(
        sum(score.text_score * score.text_weight for score in scores),
        text_weight,
    )
    assertions_score = _safe_average(
        sum(score.assertions_score * score.assertions_weight for score in scores),
        assertions_weight,
    )
    candidates_score = _safe_average(
        sum(score.candidates_score * score.candidates_weight for score in scores),
        candidates_weight,
    )
    final_score = 0.3 * text_score + 0.3 * assertions_score + 0.4 * candidates_score

    return ScoreBreakdown(
        text_score=text_score,
        assertions_score=assertions_score,
        candidates_score=candidates_score,
        final_score=final_score,
        gold_entities=sum(score.gold_entities for score in scores),
        predicted_entities=sum(score.predicted_entities for score in scores),
        matched_entities=sum(score.matched_entities for score in scores),
        text_weight=text_weight,
        assertions_weight=assertions_weight,
        candidates_weight=candidates_weight,
        file_count=len(scores),
    )
