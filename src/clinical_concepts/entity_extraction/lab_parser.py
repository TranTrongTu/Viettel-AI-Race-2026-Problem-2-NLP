"""Structure-based laboratory name and result extraction."""

from __future__ import annotations

import re

from clinical_concepts.schema import LAB_RESULT, LAB_TEST, InternalSpan

RULE_SOURCE = "general_laboratory_notation_and_synthetic_train_v1"
LAB_NAME = r"(?P<name>[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ0-9%\-]*(?:[ \t]+[A-Za-zÀ-ỹ0-9%\-]+){0,4})"
LAB_UNIT = (
    r"(?:mL/phút/1[,.]73m2|mOsm/kg|mmol/L|µmol/L|mIU/L|pmol/L|"
    r"pg/mL|ng/mL|ng/L|mg/L|g/24\s*giờ|g/L|G/L|U/L|%)"
)
LAB_RESULT_VALUE = rf"(?P<result>[<>]?\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*{LAB_UNIT})"


def _compile(value: str, *, multiline: bool = False) -> re.Pattern[str]:
    flags = re.IGNORECASE | re.UNICODE
    if multiline:
        flags |= re.MULTILINE
    return re.compile(value, flags=flags)


LAB_PAIR_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    (
        "lab_result_sentence",
        _compile(rf"\bKết\s+quả\s+{LAB_NAME}\s+(?:là|:|=)\s*{LAB_RESULT_VALUE}"),
        0.97,
    ),
    (
        "lab_index_sentence",
        _compile(rf"\bChỉ\s+số\s+{LAB_NAME}\s+(?:đo\s+được|là|:|=)\s*{LAB_RESULT_VALUE}"),
        0.97,
    ),
    (
        "lab_delimited_pair",
        _compile(
            rf"(?:^|[.\n])\s*(?:(?:Laboratory|Labs?|Xét\s+nghiệm)\s*[:\-]?\s*)?"
            rf"[-]?\s*{LAB_NAME}\s*(?:->|:|=|/)\s*{LAB_RESULT_VALUE}",
            multiline=True,
        ),
        0.95,
    ),
    (
        "lab_space_delimited_pair",
        _compile(
            rf"(?:^|[.\n])\s*[-]?\s*{LAB_NAME}\s+{LAB_RESULT_VALUE}",
            multiline=True,
        ),
        0.88,
    ),
)


def _span_from_group(
    text: str,
    match: re.Match[str],
    group: str,
    entity_type: str,
    source: str,
    confidence: float,
) -> InternalSpan:
    start, end = match.span(group)
    return InternalSpan(
        start=start,
        end=end,
        text=text[start:end],
        type=entity_type,
        source=source,
        confidence=confidence,
        metadata={"rule_source": RULE_SOURCE},
    )


def extract_lab_spans(text: str) -> list[InternalSpan]:
    spans: list[InternalSpan] = []
    for name, pattern, confidence in LAB_PAIR_PATTERNS:
        for match in pattern.finditer(text):
            spans.append(
                _span_from_group(text, match, "name", LAB_TEST, name, confidence)
            )
            spans.append(
                _span_from_group(text, match, "result", LAB_RESULT, name, confidence)
            )
    return spans


def rule_provenance() -> list[dict[str, object]]:
    return [
        {
            "name": name,
            "source": RULE_SOURCE,
            "applies_to": [LAB_TEST, LAB_RESULT],
        }
        for name, _, _ in LAB_PAIR_PATTERNS
    ]
