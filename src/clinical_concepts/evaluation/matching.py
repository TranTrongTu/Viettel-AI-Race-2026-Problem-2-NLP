"""Temporary one-to-one entity matching for local evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from clinical_concepts.evaluation.wer import text_similarity


@dataclass(frozen=True, slots=True)
class EntityMatch:
    gold_index: int
    prediction_index: int
    text_score: float
    exact_position: bool


def _position(entity: dict[str, Any]) -> tuple[int, int] | None:
    value = entity.get("position")
    if (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(item, int) for item in value)
    ):
        return value[0], value[1]
    return None


def match_entities(
    gold_entities: list[dict[str, Any]],
    predicted_entities: list[dict[str, Any]],
) -> list[EntityMatch]:
    """Greedily match entities of the same type, preferring exact positions.

    The organizer has not published entity-pairing details. This deterministic
    strategy is therefore an explicit local approximation, not an exact clone
    of the private scorer.
    """

    candidates: list[EntityMatch] = []
    for gold_index, gold in enumerate(gold_entities):
        gold_position = _position(gold)
        for prediction_index, prediction in enumerate(predicted_entities):
            if gold.get("type") != prediction.get("type"):
                continue

            prediction_position = _position(prediction)
            exact_position = gold_position is not None and gold_position == prediction_position
            similarity = text_similarity(str(gold.get("text", "")), str(prediction.get("text", "")))
            if exact_position or similarity > 0.0:
                candidates.append(
                    EntityMatch(
                        gold_index=gold_index,
                        prediction_index=prediction_index,
                        text_score=similarity,
                        exact_position=exact_position,
                    )
                )

    candidates.sort(
        key=lambda match: (
            -int(match.exact_position),
            -match.text_score,
            match.gold_index,
            match.prediction_index,
        )
    )

    matched_gold: set[int] = set()
    matched_predictions: set[int] = set()
    matches: list[EntityMatch] = []
    for candidate in candidates:
        if candidate.gold_index in matched_gold:
            continue
        if candidate.prediction_index in matched_predictions:
            continue
        matched_gold.add(candidate.gold_index)
        matched_predictions.add(candidate.prediction_index)
        matches.append(candidate)

    return sorted(matches, key=lambda match: match.gold_index)
