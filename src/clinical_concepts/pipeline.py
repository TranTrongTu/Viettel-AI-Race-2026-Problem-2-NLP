"""Main clinical concept extraction pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from clinical_concepts.assertions.rules import ASSERTION_ORDER, infer_assertions
from clinical_concepts.entity_extraction.lab_parser import extract_lab_spans
from clinical_concepts.entity_extraction.rule_based import extract_pattern_spans
from clinical_concepts.entity_extraction.section_parser import extract_section_spans
from clinical_concepts.postprocessing.merge import (
    is_model_ner_source,
    merge_spans,
    resolve_exact_boundary_type_conflicts,
)
from clinical_concepts.schema import (
    ASSERTIONS,
    CANDIDATE_ENTITY_TYPES,
    IS_HISTORICAL,
    Entity,
)

if TYPE_CHECKING:
    from clinical_concepts.assertions.classifier import TransformerAssertionClassifier
    from clinical_concepts.entity_extraction.kb_dictionary import KnowledgeBaseSpanExtractor
    from clinical_concepts.entity_extraction.supervised_lexicon import SupervisedEntityLexicon
    from clinical_concepts.knowledge_base.mapper import CandidateMapper
    from clinical_concepts.ner.model_extractor import TransformerNerExtractor


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    enable_pattern_rules: bool = True
    enable_lab_parser: bool = True
    enable_section_parser: bool = True
    enable_model_ner: bool = False
    enable_kb_dictionary: bool = False
    enable_supervised_lexicon: bool = False
    supervised_lexicon_expand_model_spans: bool = False
    assertion_mode: str = "rule"
    assertion_memory_minimum_agreement: float | None = None
    hybrid_model_additions: tuple[str, ...] = (IS_HISTORICAL,)
    model_candidate_gate_types: tuple[str, ...] = ()


DEFAULT_CONFIG = PipelineConfig()


def extract_entities(
    input_text: str,
    config: PipelineConfig = DEFAULT_CONFIG,
    *,
    candidate_mapper: CandidateMapper | None = None,
    model_extractor: TransformerNerExtractor | None = None,
    kb_extractor: KnowledgeBaseSpanExtractor | None = None,
    supervised_lexicon: SupervisedEntityLexicon | None = None,
    assertion_classifier: TransformerAssertionClassifier | None = None,
) -> list[dict[str, Any]]:
    """Extract concepts with deterministic Phase 1 structure and cue rules."""

    if not isinstance(input_text, str):
        raise TypeError("input_text must be a string")
    if config.assertion_mode not in {"rule", "model", "hybrid"}:
        raise ValueError(f"unsupported assertion mode: {config.assertion_mode}")
    if config.supervised_lexicon_expand_model_spans and not config.enable_supervised_lexicon:
        raise ValueError("lexicon model-span expansion requires supervised lexicon extraction")
    if (
        config.assertion_memory_minimum_agreement is not None
        and not 0.0 <= config.assertion_memory_minimum_agreement <= 1.0
    ):
        raise ValueError("assertion memory agreement must be in [0, 1]")
    if config.assertion_memory_minimum_agreement is not None and supervised_lexicon is None:
        raise ValueError("assertion memory requires a supervised lexicon")
    unknown_hybrid_labels = set(config.hybrid_model_additions) - ASSERTIONS
    if unknown_hybrid_labels:
        raise ValueError(f"unknown hybrid assertion labels: {sorted(unknown_hybrid_labels)}")
    unknown_candidate_gate_types = (
        set(config.model_candidate_gate_types) - CANDIDATE_ENTITY_TYPES
    )
    if unknown_candidate_gate_types:
        raise ValueError(
            f"candidate gate only supports candidate entity types: "
            f"{sorted(unknown_candidate_gate_types)}"
        )
    if config.model_candidate_gate_types and candidate_mapper is None:
        raise ValueError("model candidate gate requires a candidate mapper")

    spans = []
    model_spans = []
    if config.enable_pattern_rules:
        spans.extend(extract_pattern_spans(input_text))
    if config.enable_lab_parser:
        spans.extend(extract_lab_spans(input_text))
    if config.enable_section_parser:
        spans.extend(extract_section_spans(input_text))
    if config.enable_model_ner:
        if model_extractor is None:
            raise ValueError("enable_model_ner requires a model_extractor")
        model_spans = model_extractor.extract(input_text)
        spans.extend(model_spans)
    if config.enable_kb_dictionary:
        if kb_extractor is None:
            raise ValueError("enable_kb_dictionary requires a kb_extractor")
        spans.extend(kb_extractor.extract(input_text))
    if config.enable_supervised_lexicon:
        if supervised_lexicon is None:
            raise ValueError("enable_supervised_lexicon requires a supervised_lexicon")
        lexicon_spans = supervised_lexicon.extract(input_text)
        if config.supervised_lexicon_expand_model_spans:
            lexicon_spans = [
                lexicon_span
                for lexicon_span in lexicon_spans
                if any(
                    lexicon_span.type == model_span.type
                    and lexicon_span.start <= model_span.start
                    and lexicon_span.end >= model_span.end
                    for model_span in model_spans
                )
            ]
        spans.extend(lexicon_spans)

    merged_spans = merge_spans(spans)
    if config.enable_model_ner:
        merged_spans = resolve_exact_boundary_type_conflicts(merged_spans)

    candidate_cache: dict[tuple[int, int, str], list[str]] = {}
    gated_spans = []
    for span in merged_spans:
        key = (span.start, span.end, span.type)
        candidates = (
            candidate_mapper.map(input_text[span.start : span.end], span.type)
            if candidate_mapper is not None and span.type in CANDIDATE_ENTITY_TYPES
            else []
        )
        candidate_cache[key] = candidates
        if (
            is_model_ner_source(span.source)
            and span.type in config.model_candidate_gate_types
            and not candidates
        ):
            continue
        gated_spans.append(span)
    merged_spans = gated_spans

    model_assertions = {}
    if config.assertion_mode in {"model", "hybrid"}:
        if assertion_classifier is None:
            raise ValueError(
                f"assertion_mode={config.assertion_mode!r} requires an assertion_classifier"
            )
        model_assertions = assertion_classifier.predict(input_text, merged_spans)

    entities: list[dict[str, Any]] = []
    for span in merged_spans:
        rule_assertions = infer_assertions(
            input_text,
            span.start,
            span.end,
            span.type,
            span.metadata.get("assertions", ()),
        )
        prediction = model_assertions.get((span.start, span.end, span.type))
        predicted_assertions = prediction.assertions if prediction is not None else ()
        if config.assertion_mode == "rule":
            assertions = rule_assertions
        elif config.assertion_mode == "model":
            assertions = list(predicted_assertions)
        else:
            combined = set(rule_assertions)
            combined.update(
                label
                for label in predicted_assertions
                if label in config.hybrid_model_additions
            )
            assertions = [label for label in ASSERTION_ORDER if label in combined]
        if config.assertion_memory_minimum_agreement is not None:
            memorized_assertions = supervised_lexicon.assertions(
                input_text[span.start : span.end],
                span.type,
                minimum_agreement=config.assertion_memory_minimum_agreement,
            )
            if memorized_assertions is not None:
                assertions = memorized_assertions
        entities.append(
            Entity(
                text=input_text[span.start : span.end],
                type=span.type,
                position=(span.start, span.end),
                assertions=assertions,
                candidates=candidate_cache[(span.start, span.end, span.type)],
            ).to_dict()
        )
    return entities
