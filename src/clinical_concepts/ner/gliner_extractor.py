"""Offline GLiNER span extraction with exact original-text offsets."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from clinical_concepts.schema import (
    DIAGNOSIS,
    ENTITY_TYPES,
    LAB_RESULT,
    LAB_TEST,
    MEDICATION,
    SYMPTOM,
    InternalSpan,
)


DEFAULT_GLINER_LABELS: dict[str, str] = {
    "symptom": SYMPTOM,
    "disease": DIAGNOSIS,
    "drug": MEDICATION,
    "laboratory test": LAB_TEST,
    "test result": LAB_RESULT,
}

CLINICAL_GLINER_LABELS: dict[str, str] = {
    "medical symptom or clinical sign": SYMPTOM,
    "medical diagnosis or disease": DIAGNOSIS,
    "medication or drug": MEDICATION,
    "laboratory test or clinical measurement": LAB_TEST,
    "laboratory result or measured value": LAB_RESULT,
}

DISCOVERY_GLINER_LABELS: dict[str, str] = {
    "symptom": SYMPTOM,
    "disease": DIAGNOSIS,
    "laboratory test": LAB_TEST,
}


def _word_windows(
    text: str,
    *,
    maximum_words: int,
    overlap_words: int,
) -> list[tuple[int, int]]:
    if maximum_words < 1:
        raise ValueError("maximum_words must be positive")
    if overlap_words < 0 or overlap_words >= maximum_words:
        raise ValueError("overlap_words must be in [0, maximum_words)")
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []

    windows: list[tuple[int, int]] = []
    first = 0
    while first < len(words):
        last = min(first + maximum_words, len(words))
        windows.append((words[first].start(), words[last - 1].end()))
        if last == len(words):
            break
        first = last - overlap_words
    return windows


def _merge_predictions(spans: Sequence[InternalSpan]) -> list[InternalSpan]:
    ranked = sorted(
        spans,
        key=lambda span: (
            -span.confidence,
            -(span.end - span.start),
            span.start,
            span.end,
            span.type,
        ),
    )
    selected: list[InternalSpan] = []
    seen: set[tuple[int, int, str]] = set()
    for span in ranked:
        key = (span.start, span.end, span.type)
        if key in seen:
            continue
        seen.add(key)
        selected.append(span)
    return sorted(selected, key=lambda span: (span.start, span.end, span.type))


class GlinerNerExtractor:
    """Use a local GLiNER checkpoint as a zero-shot clinical span proposer."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        label_mapping: Mapping[str, str] | None = None,
        minimum_confidence: float = 0.2,
        minimum_confidence_by_type: Mapping[str, float] | None = None,
        maximum_words: int = 300,
        overlap_words: int = 48,
        device: str = "cpu",
        model: Any | None = None,
    ) -> None:
        if not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("minimum_confidence must be between zero and one")
        self.label_mapping = dict(label_mapping or DEFAULT_GLINER_LABELS)
        if not self.label_mapping:
            raise ValueError("label_mapping must not be empty")
        unknown_types = set(self.label_mapping.values()) - ENTITY_TYPES
        if unknown_types:
            raise ValueError(f"unknown GLiNER entity types: {sorted(unknown_types)}")

        self.minimum_confidence = float(minimum_confidence)
        self.minimum_confidence_by_type = {
            entity_type: float(threshold)
            for entity_type, threshold in (minimum_confidence_by_type or {}).items()
        }
        unknown_threshold_types = set(self.minimum_confidence_by_type) - ENTITY_TYPES
        if unknown_threshold_types:
            raise ValueError(
                f"unknown GLiNER threshold types: {sorted(unknown_threshold_types)}"
            )
        if any(
            threshold < 0.0 or threshold > 1.0
            for threshold in self.minimum_confidence_by_type.values()
        ):
            raise ValueError("GLiNER type thresholds must be between zero and one")

        self.maximum_words = int(maximum_words)
        self.overlap_words = int(overlap_words)
        _word_windows(
            "validation",
            maximum_words=self.maximum_words,
            overlap_words=self.overlap_words,
        )

        if model is None:
            from gliner import GLiNER

            if device == "auto":
                try:
                    import torch

                    device = "cuda" if torch.cuda.is_available() else "cpu"
                except ImportError:
                    device = "cpu"

            model = GLiNER.from_pretrained(
                str(model_dir),
                local_files_only=True,
                map_location=device,
            )
        self.model = model

    def extract(self, text: str) -> list[InternalSpan]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        labels = list(self.label_mapping)
        floor = min(
            [self.minimum_confidence, *self.minimum_confidence_by_type.values()]
        )
        predictions: list[InternalSpan] = []
        for window_start, window_end in _word_windows(
            text,
            maximum_words=self.maximum_words,
            overlap_words=self.overlap_words,
        ):
            window = text[window_start:window_end]
            raw_entities = self.model.predict_entities(
                window,
                labels,
                threshold=floor,
                flat_ner=True,
                multi_label=False,
            )
            for raw in raw_entities:
                label = str(raw.get("label", ""))
                entity_type = self.label_mapping.get(label)
                if entity_type is None:
                    continue
                confidence = float(raw.get("score", 0.0))
                threshold = self.minimum_confidence_by_type.get(
                    entity_type, self.minimum_confidence
                )
                if confidence < threshold:
                    continue
                local_start = int(raw["start"])
                local_end = int(raw["end"])
                if not 0 <= local_start < local_end <= len(window):
                    continue
                start = window_start + local_start
                end = window_start + local_end
                raw_text = str(raw.get("text", ""))
                if window[local_start:local_end] != raw_text:
                    continue
                if text[start:end] != raw_text:
                    continue
                predictions.append(
                    InternalSpan(
                        start=start,
                        end=end,
                        text=raw_text,
                        type=entity_type,
                        source="gliner_zero_shot",
                        confidence=confidence,
                        metadata={"gliner_label": label},
                    )
                )
        return _merge_predictions(predictions)


__all__ = [
    "CLINICAL_GLINER_LABELS",
    "DEFAULT_GLINER_LABELS",
    "DISCOVERY_GLINER_LABELS",
    "GlinerNerExtractor",
]
