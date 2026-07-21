"""Utilities for preparing and restoring model-based NER spans."""

from clinical_concepts.ner.alignment import (
    AlignmentError,
    DecodedSpan,
    TokenizedText,
    align_entities_to_tags,
    decode_tags,
    tokenize_with_offsets,
    validate_tag_round_trip,
)
from clinical_concepts.ner.windowing import (
    TokenWindow,
    build_sliding_windows,
    validate_entity_window_coverage,
    validate_token_window_coverage,
)
from clinical_concepts.ner.transformer_data import (
    TransformerNerFeature,
    build_document_features,
    build_label_maps,
    export_transformer_features,
)
from clinical_concepts.ner.model_extractor import (
    ModelSpan,
    TransformerNerExtractor,
    decode_model_window,
    merge_model_windows,
)
from clinical_concepts.ner.gliner_extractor import (
    DISCOVERY_GLINER_LABELS,
    GlinerNerExtractor,
)

__all__ = [
    "AlignmentError",
    "DecodedSpan",
    "TokenWindow",
    "TokenizedText",
    "align_entities_to_tags",
    "build_sliding_windows",
    "decode_tags",
    "tokenize_with_offsets",
    "validate_entity_window_coverage",
    "validate_tag_round_trip",
    "validate_token_window_coverage",
    "TransformerNerFeature",
    "build_document_features",
    "build_label_maps",
    "export_transformer_features",
    "ModelSpan",
    "TransformerNerExtractor",
    "decode_model_window",
    "merge_model_windows",
    "DISCOVERY_GLINER_LABELS",
    "GlinerNerExtractor",
]
