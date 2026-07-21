"""Deterministic duplicate and overlap handling for extracted spans."""

from __future__ import annotations

from clinical_concepts.schema import InternalSpan


MODEL_NER_SOURCES = frozenset(
    {"transformer_ner", "gliner_zero_shot", "official_train_lexicon"}
)


def is_model_ner_source(source: str) -> bool:
    return source in MODEL_NER_SOURCES


def _overlaps(left: InternalSpan, right: InternalSpan) -> bool:
    return left.start < right.end and right.start < left.end


def merge_spans(spans: list[InternalSpan]) -> list[InternalSpan]:
    """Keep the strongest same-type span and preserve non-conflicting types."""

    ranked = sorted(
        spans,
        key=lambda span: (
            -span.confidence,
            -(span.end - span.start),
            span.start,
            span.end,
            span.type,
            span.source,
        ),
    )
    selected: list[InternalSpan] = []
    for candidate in ranked:
        duplicate_or_conflict = any(
            candidate.type == existing.type and _overlaps(candidate, existing)
            for existing in selected
        )
        if not duplicate_or_conflict:
            selected.append(candidate)
    return sorted(selected, key=lambda span: (span.start, span.end, span.type))


def resolve_exact_boundary_type_conflicts(
    spans: list[InternalSpan],
) -> list[InternalSpan]:
    """Keep one type per boundary and preserve verified rule precision."""

    ranked = sorted(
        spans,
        key=lambda span: (
            is_model_ner_source(span.source),
            -span.confidence,
            span.type,
            span.source,
        ),
    )
    selected: dict[tuple[int, int], InternalSpan] = {}
    for span in ranked:
        selected.setdefault((span.start, span.end), span)
    return sorted(selected.values(), key=lambda span: (span.start, span.end, span.type))
