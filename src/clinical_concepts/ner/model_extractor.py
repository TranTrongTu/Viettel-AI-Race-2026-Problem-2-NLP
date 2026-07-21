"""Local transformer NER inference with tolerant BILOU span restoration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from clinical_concepts.io import read_json
from clinical_concepts.schema import (
    DIAGNOSIS,
    ENTITY_TYPES,
    LAB_RESULT,
    LAB_TEST,
    MEDICATION,
    SYMPTOM,
    InternalSpan,
)
from clinical_concepts.transformers_compat import load_local_fast_tokenizer


NER_TYPE_ALIASES = {
    "diagnosis": DIAGNOSIS,
    "lab_result": LAB_RESULT,
    "lab_test": LAB_TEST,
    "medication": MEDICATION,
    "symptom": SYMPTOM,
}


@dataclass(frozen=True, slots=True)
class ModelSpan:
    start: int
    end: int
    type: str
    confidence: float


def _split_tag(tag: str) -> tuple[str, str] | None:
    if tag == "O":
        return "O", ""
    if "-" not in tag:
        return None
    prefix, entity_type = tag.split("-", 1)
    if prefix not in {"B", "I", "L", "U"} or entity_type not in ENTITY_TYPES:
        return None
    return prefix, entity_type


def decode_model_window(
    offsets: Sequence[Sequence[int]],
    tags: Sequence[str | None],
    confidences: Sequence[float],
    *,
    minimum_confidence: float = 0.0,
) -> list[ModelSpan]:
    """Repair invalid BILOU transitions and restore exact character spans."""

    if not len(offsets) == len(tags) == len(confidences):
        raise ValueError("offset, tag, and confidence lengths differ")
    spans: list[ModelSpan] = []
    open_start: int | None = None
    open_end: int | None = None
    open_type: str | None = None
    open_scores: list[float] = []

    def close_open() -> None:
        nonlocal open_start, open_end, open_type, open_scores
        if open_start is not None and open_end is not None and open_type is not None:
            confidence = sum(open_scores) / len(open_scores)
            if confidence >= minimum_confidence:
                spans.append(ModelSpan(open_start, open_end, open_type, confidence))
        open_start = None
        open_end = None
        open_type = None
        open_scores = []

    for raw_offset, raw_tag, raw_confidence in zip(offsets, tags, confidences):
        start, end = int(raw_offset[0]), int(raw_offset[1])
        if raw_tag is None or (start, end) == (0, 0):
            close_open()
            continue
        parsed = _split_tag(raw_tag)
        if parsed is None:
            close_open()
            continue
        prefix, entity_type = parsed
        confidence = float(raw_confidence)
        if prefix == "O":
            close_open()
        elif prefix == "U":
            close_open()
            if confidence >= minimum_confidence:
                spans.append(ModelSpan(start, end, entity_type, confidence))
        elif prefix == "B":
            close_open()
            open_start, open_end, open_type = start, end, entity_type
            open_scores = [confidence]
        elif prefix == "I":
            if open_start is None or open_type != entity_type:
                close_open()
                open_start, open_end, open_type = start, end, entity_type
                open_scores = [confidence]
            else:
                open_end = end
                open_scores.append(confidence)
        elif prefix == "L":
            if open_start is None or open_type != entity_type:
                close_open()
                if confidence >= minimum_confidence:
                    spans.append(ModelSpan(start, end, entity_type, confidence))
            else:
                open_end = end
                open_scores.append(confidence)
                close_open()
    close_open()
    return spans


def merge_model_windows(spans: Sequence[ModelSpan]) -> list[ModelSpan]:
    """Resolve duplicate and conflicting overlap predictions by confidence."""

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
    selected: list[ModelSpan] = []
    for candidate in ranked:
        if any(
            candidate.start < existing.end and existing.start < candidate.end
            for existing in selected
        ):
            continue
        selected.append(candidate)
    return sorted(selected, key=lambda span: (span.start, span.end, span.type))


def filter_model_spans_by_confidence(
    spans: Sequence[ModelSpan],
    *,
    minimum_confidence: float,
    minimum_confidence_by_type: Mapping[str, float] | None = None,
) -> list[ModelSpan]:
    """Apply calibrated per-type thresholds before cross-window overlap merge."""

    default = float(minimum_confidence)
    thresholds = {
        str(entity_type): float(value)
        for entity_type, value in (minimum_confidence_by_type or {}).items()
    }
    unknown = set(thresholds) - ENTITY_TYPES
    if unknown:
        raise ValueError(f"unknown NER threshold entity types: {sorted(unknown)}")
    for entity_type, value in {"default": default, **thresholds}.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"NER confidence threshold must be in [0, 1]: {entity_type}")
    return [
        span
        for span in spans
        if span.confidence >= thresholds.get(span.type, default)
    ]


def parse_confidence_thresholds(value: str) -> dict[str, float]:
    """Parse an ASCII ``type=value`` list for portable Windows CLI usage."""

    result: dict[str, float] = {}
    if not value.strip():
        return result
    for item in value.split(","):
        name, separator, raw_threshold = item.partition("=")
        if not separator:
            raise ValueError(f"invalid NER type threshold item: {item!r}")
        entity_type = NER_TYPE_ALIASES.get(name.strip().casefold(), name.strip())
        result[entity_type] = float(raw_threshold)
    filter_model_spans_by_confidence(
        (),
        minimum_confidence=0.0,
        minimum_confidence_by_type=result,
    )
    return result


def parse_maximum_characters(value: str) -> dict[str, int]:
    """Parse an ASCII ``type=integer`` list for model span length gates."""

    result: dict[str, int] = {}
    if not value.strip():
        return result
    for item in value.split(","):
        name, separator, raw_value = item.partition("=")
        if not separator:
            raise ValueError(f"invalid NER length-gate item: {item!r}")
        entity_type = NER_TYPE_ALIASES.get(name.strip().casefold(), name.strip())
        maximum = int(raw_value)
        if maximum < 1 or str(maximum) != raw_value.strip():
            raise ValueError("NER maximum characters must be positive integers")
        result[entity_type] = maximum
    filter_model_spans_by_structure(
        (),
        maximum_characters_by_type=result,
    )
    return result


def parse_entity_types(value: str) -> tuple[str, ...]:
    """Parse comma-separated official labels or portable ASCII aliases."""

    result: list[str] = []
    for raw_name in value.split(","):
        name = raw_name.strip()
        if not name:
            continue
        entity_type = NER_TYPE_ALIASES.get(name.casefold(), name)
        if entity_type not in ENTITY_TYPES:
            raise ValueError(f"unknown entity type: {name}")
        if entity_type not in result:
            result.append(entity_type)
    return tuple(result)


def filter_model_spans_by_structure(
    spans: Sequence[ModelSpan],
    *,
    maximum_characters_by_type: Mapping[str, int] | None = None,
    reject_leading_punctuation: bool = False,
) -> list[ModelSpan]:
    maximums = {
        str(entity_type): int(value)
        for entity_type, value in (maximum_characters_by_type or {}).items()
    }
    unknown = set(maximums) - ENTITY_TYPES
    if unknown:
        raise ValueError(f"unknown NER length-gate entity types: {sorted(unknown)}")
    if any(value < 1 for value in maximums.values()):
        raise ValueError("NER maximum characters must be positive")
    return [
        span
        for span in spans
        if span.end - span.start <= maximums.get(span.type, span.end - span.start)
        and not (
            reject_leading_punctuation
            and getattr(span, "text", "")[:1] in {",", ";", ":"}
        )
    ]


class TransformerNerExtractor:
    """Load one frozen token-classification checkpoint and run offline inference."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        device: str = "auto",
        batch_size: int = 8,
        minimum_confidence: float | None = None,
        minimum_confidence_by_type: Mapping[str, float] | None = None,
        maximum_characters_by_type: Mapping[str, int] | None = None,
        reject_leading_punctuation: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForTokenClassification

        self.model_dir = Path(model_dir)
        metadata_path = self.model_dir / "ner_metadata.json"
        metadata = read_json(metadata_path)
        if not isinstance(metadata, dict):
            raise ValueError(f"{metadata_path} must contain one JSON object")
        self.metadata = metadata
        self.max_length = int(metadata["max_length"])
        self.stride = int(metadata["stride"])
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        configured_threshold = float(metadata.get("minimum_span_confidence", 0.55))
        self.minimum_confidence = (
            configured_threshold
            if minimum_confidence is None
            else float(minimum_confidence)
        )
        self.minimum_confidence_by_type = {
            str(entity_type): float(value)
            for entity_type, value in (minimum_confidence_by_type or {}).items()
        }
        filter_model_spans_by_confidence(
            (),
            minimum_confidence=self.minimum_confidence,
            minimum_confidence_by_type=self.minimum_confidence_by_type,
        )
        self.maximum_characters_by_type = {
            str(entity_type): int(value)
            for entity_type, value in (maximum_characters_by_type or {}).items()
        }
        self.reject_leading_punctuation = bool(reject_leading_punctuation)
        filter_model_spans_by_structure(
            (),
            maximum_characters_by_type=self.maximum_characters_by_type,
            reject_leading_punctuation=self.reject_leading_punctuation,
        )
        raw_id2label = metadata.get("id2label")
        if not isinstance(raw_id2label, dict):
            raise ValueError("NER metadata requires id2label")
        self.id2label = {int(key): str(value) for key, value in raw_id2label.items()}

        self.tokenizer = load_local_fast_tokenizer(self.model_dir)
        if not self.tokenizer.is_fast:
            raise ValueError("NER checkpoint tokenizer must be fast")
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_dir,
            local_files_only=True,
        )
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    def extract(self, text: str) -> list[InternalSpan]:
        import torch

        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            padding=False,
        )
        input_windows = encoded["input_ids"]
        if input_windows and isinstance(input_windows[0], int):
            input_windows = [input_windows]
        attention_windows = encoded["attention_mask"]
        if attention_windows and isinstance(attention_windows[0], int):
            attention_windows = [attention_windows]
        offset_windows = encoded["offset_mapping"]
        if offset_windows and offset_windows[0] and isinstance(offset_windows[0][0], int):
            offset_windows = [offset_windows]
        special_windows = encoded["special_tokens_mask"]
        if special_windows and isinstance(special_windows[0], int):
            special_windows = [special_windows]
        token_type_windows = encoded.get("token_type_ids")
        if token_type_windows and isinstance(token_type_windows[0], int):
            token_type_windows = [token_type_windows]

        all_spans: list[ModelSpan] = []
        for batch_start in range(0, len(input_windows), self.batch_size):
            batch_end = min(batch_start + self.batch_size, len(input_windows))
            model_items: list[dict[str, list[int]]] = []
            for index in range(batch_start, batch_end):
                item = {
                    "input_ids": input_windows[index],
                    "attention_mask": attention_windows[index],
                }
                if token_type_windows is not None:
                    item["token_type_ids"] = token_type_windows[index]
                model_items.append(item)
            padded = self.tokenizer.pad(
                model_items,
                padding=True,
                return_tensors="pt",
            )
            model_inputs = {key: value.to(self.device) for key, value in padded.items()}
            with torch.no_grad():
                logits = self.model(**model_inputs).logits
                probabilities = torch.softmax(logits, dim=-1)
                confidence_values, prediction_ids = probabilities.max(dim=-1)

            for local_index, window_index in enumerate(range(batch_start, batch_end)):
                length = len(input_windows[window_index])
                offsets: list[tuple[int, int]] = []
                tags: list[str | None] = []
                confidences: list[float] = []
                for token_index in range(length):
                    raw_offset = offset_windows[window_index][token_index]
                    is_special = int(special_windows[window_index][token_index])
                    offset = (
                        (0, 0)
                        if is_special
                        else (int(raw_offset[0]), int(raw_offset[1]))
                    )
                    offsets.append(offset)
                    if is_special:
                        tags.append(None)
                        confidences.append(1.0)
                    else:
                        label_id = int(prediction_ids[local_index, token_index].item())
                        tags.append(self.id2label.get(label_id, "O"))
                        confidences.append(
                            float(confidence_values[local_index, token_index].item())
                        )
                all_spans.extend(
                    decode_model_window(
                        offsets,
                        tags,
                        confidences,
                        minimum_confidence=self.minimum_confidence,
                    )
                )

        filtered = filter_model_spans_by_confidence(
            all_spans,
            minimum_confidence=self.minimum_confidence,
            minimum_confidence_by_type=self.minimum_confidence_by_type,
        )
        structured = [
            span
            for span in filtered
            if span.end - span.start
            <= self.maximum_characters_by_type.get(span.type, span.end - span.start)
            and not (
                self.reject_leading_punctuation
                and text[span.start : span.start + 1] in {",", ";", ":"}
            )
        ]
        merged = merge_model_windows(structured)
        return [
            InternalSpan(
                start=span.start,
                end=span.end,
                text=text[span.start : span.end],
                type=span.type,
                source="transformer_ner",
                confidence=span.confidence,
                metadata={
                    "model_dir": str(self.model_dir).replace("\\", "/"),
                    "confidence_threshold": self.minimum_confidence_by_type.get(
                        span.type, self.minimum_confidence
                    ),
                    "maximum_characters": self.maximum_characters_by_type.get(span.type),
                },
            )
            for span in merged
            if 0 <= span.start < span.end <= len(text)
        ]
