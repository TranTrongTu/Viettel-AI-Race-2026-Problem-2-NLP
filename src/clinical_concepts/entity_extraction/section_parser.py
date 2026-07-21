"""Section-semantic extraction for bare list items in clinical notes."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from clinical_concepts.schema import DIAGNOSIS, SYMPTOM, InternalSpan

RULE_SOURCE = "clinical_section_conventions_and_synthetic_train_v1"
BULLET_RE = re.compile(r"^[ \t]*[-*•][ \t]+(?P<content>.+?)[ \t]*$", flags=re.UNICODE)
NEGATED_PREFIX_RE = re.compile(
    r"(?iu)^(?:không\s+ghi\s+nhận|không\s+có|không\s+thấy|phủ\s+nhận)\s+"
)
NON_DIAGNOSIS_HISTORY_RE = re.compile(
    r"(?iu)\b(?:thuốc|medications?|mẹ|bố|cha|anh\s+trai|chị\s+gái|"
    r"em\s+gái|gia\s+đình|family)\b"
)


@dataclass(frozen=True, slots=True)
class SectionSpec:
    entity_type: str
    assertions: tuple[str, ...] = ()


def _fold_heading(value: str) -> str:
    decomposed = unicodedata.normalize("NFD", value.casefold())
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    without_marks = without_marks.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", without_marks).strip()


def _section_spec(line: str) -> SectionSpec | None:
    heading = _fold_heading(line)
    if re.fullmatch(r"(?:trieu chung|symptoms?)(?: hien tai)?", heading):
        return SectionSpec(SYMPTOM)
    if re.fullmatch(r"(?:benh su cu|tien su(?: benh)?|past medical history)", heading):
        return SectionSpec(DIAGNOSIS, ("isHistorical",))
    if re.fullmatch(r"(?:ket luan|chan doan|assessment|impression)", heading):
        return SectionSpec(DIAGNOSIS)
    return None


def extract_section_spans(text: str) -> list[InternalSpan]:
    spans: list[InternalSpan] = []
    current_section: SectionSpec | None = None
    offset = 0

    for line_with_end in text.splitlines(keepends=True):
        line = line_with_end.rstrip("\r\n")
        section = _section_spec(line)
        if section is not None:
            current_section = section
            offset += len(line_with_end)
            continue

        bullet = BULLET_RE.match(line)
        if bullet is None:
            if line.strip():
                current_section = None
            offset += len(line_with_end)
            continue
        if current_section is None:
            offset += len(line_with_end)
            continue

        content_start, content_end = bullet.span("content")
        content = line[content_start:content_end]
        assertions = current_section.assertions
        negated_prefix = NEGATED_PREFIX_RE.match(content)
        if negated_prefix is not None and current_section.entity_type == SYMPTOM:
            content_start += negated_prefix.end()
            content = line[content_start:content_end]
            assertions = ("isNegated",)

        if current_section.entity_type == DIAGNOSIS and NON_DIAGNOSIS_HISTORY_RE.search(content):
            offset += len(line_with_end)
            continue
        if not content.strip():
            offset += len(line_with_end)
            continue

        start = offset + content_start
        end = offset + content_end
        spans.append(
            InternalSpan(
                start=start,
                end=end,
                text=text[start:end],
                type=current_section.entity_type,
                source="section_bare_bullet",
                confidence=0.9,
                metadata={
                    "assertions": assertions,
                    "rule_source": RULE_SOURCE,
                },
            )
        )
        offset += len(line_with_end)

    return spans


def rule_provenance() -> list[dict[str, object]]:
    return [
        {
            "name": "section_bare_bullet",
            "source": RULE_SOURCE,
            "applies_to": [SYMPTOM, DIAGNOSIS],
        }
    ]
