"""General clinical cue and structure rules for the Phase 1 baseline."""

from __future__ import annotations

import re
from dataclasses import dataclass

from clinical_concepts.schema import DIAGNOSIS, MEDICATION, SYMPTOM, InternalSpan

RULE_SOURCE = "clinical_conventions_and_synthetic_train_v1"
PHRASE = r"(?P<entity>[^.;\n]+?)"
DRUG_MENTION = (
    r"(?P<entity>[A-Za-zÀ-ỹ][A-Za-zÀ-ỹ\s-]{1,60}?\s+"
    r"\d+(?:[.,]\d+)?\s*(?:mcg/g|µg/g|mg/mL|mg|mcg|µg|g)"
    r"(?:\s+(?:po|oral|uống|đường\s+uống|iv|tiêm\s+tĩnh\s+mạch|"
    r"im|tiêm\s+bắp|sc|tiêm\s+dưới\s+da|td|dán\s+qua\s+da))?"
    r"(?:\s+(?:daily|qd|bid|tid|qid|mỗi\s+ngày|hàng\s+ngày|"
    r"ngày\s+\d+\s+lần))?)"
)


@dataclass(frozen=True, slots=True)
class PatternRule:
    name: str
    entity_type: str
    pattern: re.Pattern[str]
    assertions: tuple[str, ...] = ()
    confidence: float = 0.9
    source: str = RULE_SOURCE


def _compile(value: str) -> re.Pattern[str]:
    return re.compile(value, flags=re.IGNORECASE | re.UNICODE)


PATTERN_RULES: tuple[PatternRule, ...] = (
    PatternRule(
        name="positive_symptom_cues",
        entity_type=SYMPTOM,
        pattern=_compile(
            rf"\b(?:đến\s+khám\s+vì|mô\s+tả|than\s+phiền|"
            rf"biểu\s+hiện\s+nổi\s+bật\s+là|khám\s+hiện\s+tại\s*:|"
            rf"chief\s+complaint\s*:|cc\s*[-:])\s*{PHRASE}"
            rf"(?=\s+(?:nhưng|song|tuy\s+nhiên)\b|[.;\n]|$)"
        ),
        confidence=0.92,
    ),
    PatternRule(
        name="negated_symptom_cues",
        entity_type=SYMPTOM,
        pattern=_compile(
            rf"\b(?:không\s+ghi\s+nhận|phủ\s+nhận|không\s+hề\s+có|"
            rf"không\s+có|không\s+thấy|hiện\s+chưa\s+thấy\s+biểu\s+hiện|"
            rf"ros\s+âm\s+tính\s+với)\s+{PHRASE}(?=[.;\n]|$)"
        ),
        assertions=("isNegated",),
        confidence=0.95,
    ),
    PatternRule(
        name="historical_diagnosis_cues",
        entity_type=DIAGNOSIS,
        pattern=_compile(
            rf"\b(?:đã\s+từng\s+được\s+chẩn\s+đoán|hồ\s+sơ\s+cũ\s+ghi\s+nhận|"
            rf"một\s+chẩn\s+đoán\s+trong\s+bệnh\s+án\s+trước\s+là|"
            rf"tiền\s+căn(?:\s+ghi\s+nhận)?\s*:?|"
            rf"past\s+medical\s+history\s*:\s*trước\s+đây\s+được\s+xác\s+định|"
            rf"pmh\s*[-:])\s*{PHRASE}(?=[.;\n]|$)"
        ),
        assertions=("isHistorical",),
        confidence=0.95,
    ),
    PatternRule(
        name="family_diagnosis_cues",
        entity_type=DIAGNOSIS,
        pattern=_compile(
            rf"\b(?:(?:mẹ|bố|cha|anh\s+trai|chị\s+gái)\s+"
            rf"(?:người\s+bệnh|bệnh\s+nhân)?\s*(?:mắc|đang\s+điều\s+trị|"
            rf"được\s+theo\s+dõi\s+vì)|gia\s+đình\s+có\s+người\s+mắc|"
            rf"family\s+history\s*:\s*(?:em\s+gái|anh\s+trai|chị\s+gái)\s+có|"
            rf"fh\s*[-:]\s*(?:cô|dì|chú|bác)\s+(?:ruột\s+)?mắc)\s*"
            rf"{PHRASE}(?=[.;\n]|$)"
        ),
        assertions=("isFamily",),
        confidence=0.95,
    ),
    PatternRule(
        name="current_diagnosis_cues",
        entity_type=DIAGNOSIS,
        pattern=_compile(
            rf"\b(?:chẩn\s+đoán\s+hiện\s+tại|bác\s+sĩ\s+kết\s+luận|"
            rf"nhận\s+định(?:\s+sau\s+hội\s+chẩn)?|đánh\s+giá|assessment|"
            rf"impression)\s*[:\-]?\s*{PHRASE}(?=[.;\n]|$)"
        ),
        confidence=0.94,
    ),
    PatternRule(
        name="historical_medication_structure",
        entity_type=MEDICATION,
        pattern=_compile(
            rf"\b(?:thuốc\s+đã\s+dùng\s+trước\s+đợt\s+khám\s*:|"
            rf"thuốc\s+từng\s+sử\s+dụng\s*:|trước\s+đây\s+dùng|"
            rf"trước\s+đợt\s+này\s+người\s+bệnh\s+từng\s+sử\s+dụng|"
            rf"đơn\s+thuốc\s+(?:cũ|trước\s+đây)\s+(?:có|gồm)|"
            rf"home\s+medications?\s*:|meds?\s+prior\s+to\s+admission\s*[-:])\s*"
            rf"{DRUG_MENTION}(?=[.;\n]|$)"
        ),
        assertions=("isHistorical",),
        confidence=0.96,
    ),
    PatternRule(
        name="current_medication_structure",
        entity_type=MEDICATION,
        pattern=_compile(
            rf"\b(?:đang\s+dùng|được\s+kê|bắt\s+đầu\s+dùng)\s+"
            rf"{DRUG_MENTION}(?=[.;\n]|$)"
        ),
        confidence=0.92,
    ),
)


def _trim_group(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ",:"):
        end -= 1
    return start, end


def extract_pattern_spans(text: str) -> list[InternalSpan]:
    spans: list[InternalSpan] = []
    for rule in PATTERN_RULES:
        for match in rule.pattern.finditer(text):
            start, end = _trim_group(text, *match.span("entity"))
            if start >= end:
                continue
            spans.append(
                InternalSpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    type=rule.entity_type,
                    source=rule.name,
                    confidence=rule.confidence,
                    metadata={
                        "assertions": rule.assertions,
                        "rule_source": rule.source,
                    },
                )
            )
    return spans


def rule_provenance() -> list[dict[str, object]]:
    return [
        {
            "name": rule.name,
            "source": rule.source,
            "applies_to": [rule.entity_type],
        }
        for rule in PATTERN_RULES
    ]
