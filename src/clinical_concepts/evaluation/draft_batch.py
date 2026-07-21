"""Parse and audit LLM-assisted clinical draft batches without promoting them to manual data."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import (
    CANDIDATE_ENTITY_TYPES,
    DIAGNOSIS,
    ENTITY_TYPES,
    IS_FAMILY,
    IS_HISTORICAL,
    IS_NEGATED,
    MEDICATION,
)
from clinical_concepts.validator import validate_output_entities


DOCUMENT_RE = re.compile(r"(?m)^Mã:\s*(?P<id>\d{4})\s*$")
ENTITY_RE = re.compile(
    r'^\s*[-*]\s*"(?P<text>.+?)"\s*\|\s*(?P<type>[^|]+?)(?P<rest>\s*\|.*)?\s*$'
)
PROVENANCE_RE = re.compile(r"^\s*[-*]\s*(?P<key>[a-z_]+):\s*(?P<value>.+?)\s*$")
ASSERTION_RE = re.compile(r"assertion:\s*([^|]+)", re.IGNORECASE)
CANDIDATE_RE = re.compile(r"(?:ICD-10|RxNorm):\s*([^|]+)", re.IGNORECASE)

ASSERTION_MAP = {
    "PRESENT": (),
    "ABSENT": (IS_NEGATED,),
    "FAMILY": (IS_FAMILY,),
    "HISTORICAL": (IS_HISTORICAL,),
    IS_NEGATED.casefold(): (IS_NEGATED,),
    IS_FAMILY.casefold(): (IS_FAMILY,),
    IS_HISTORICAL.casefold(): (IS_HISTORICAL,),
}

FAMILY_CUE_RE = re.compile(
    r"\b(mẹ|cha|bố|chị|anh|em|dì|cậu|chú|bác|ông|bà|vợ|chồng|gia đình)\b",
    re.IGNORECASE,
)
HISTORY_CUE_RE = re.compile(
    r"\b(tiền sử|trước đây|từng|đã điều trị|năm \d{4}|thời niên thiếu|lúc nhỏ)\b",
    re.IGNORECASE,
)
NEGATION_CUE_RE = re.compile(
    r"\b(không|chưa|phủ nhận|không có|không ghi nhận|chưa thấy|hết)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DraftIssue:
    severity: str
    code: str
    document_id: str | None
    message: str

    def to_dict(self) -> dict[str, str | None]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class DraftEntitySpec:
    text: str
    type: str
    assertions: tuple[str, ...]
    raw_candidate: str | None


@dataclass(slots=True)
class DraftDocument:
    document_id: str
    text: str
    entities: list[dict[str, Any]]
    provenance: dict[str, str]
    candidate_specs: list[dict[str, Any]]
    issues: list[DraftIssue]


def _split_sections(document_id: str, block: str) -> tuple[str, str, str]:
    if "Nội dung:" not in block or "Thực thể:" not in block or "Provenance draft:" not in block:
        raise ValueError(f"{document_id}: missing Nội dung/Thực thể/Provenance draft section")
    after_content = block.split("Nội dung:", 1)[1]
    content, after_entities = after_content.split("Thực thể:", 1)
    entities, provenance = after_entities.split("Provenance draft:", 1)
    return content.strip(), entities.strip(), provenance.strip()


def _parse_assertions(document_id: str, rest: str, issues: list[DraftIssue]) -> tuple[str, ...]:
    match = ASSERTION_RE.search(rest)
    if match is None:
        return ()
    raw_value = match.group(1).strip()
    key = raw_value if raw_value in ASSERTION_MAP else raw_value.casefold()
    assertions = ASSERTION_MAP.get(key)
    if assertions is None:
        issues.append(
            DraftIssue("error", "unsupported_assertion", document_id, raw_value)
        )
        return ()
    return assertions


def _parse_entity_specs(
    document_id: str,
    section: str,
    issues: list[DraftIssue],
) -> list[DraftEntitySpec]:
    specs: list[DraftEntitySpec] = []
    for line_number, line in enumerate(section.splitlines(), 1):
        if not line.strip():
            continue
        match = ENTITY_RE.match(line)
        if match is None:
            issues.append(
                DraftIssue(
                    "error",
                    "invalid_entity_line",
                    document_id,
                    f"entity line {line_number}: {line.strip()}",
                )
            )
            continue
        entity_type = match.group("type").strip()
        if entity_type not in ENTITY_TYPES:
            issues.append(
                DraftIssue("error", "unsupported_entity_type", document_id, entity_type)
            )
        rest = match.group("rest") or ""
        candidate_match = CANDIDATE_RE.search(rest)
        specs.append(
            DraftEntitySpec(
                text=match.group("text"),
                type=entity_type,
                assertions=_parse_assertions(document_id, rest, issues),
                raw_candidate=(candidate_match.group(1).strip() if candidate_match else None),
            )
        )
    return specs


def _parse_provenance(section: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in section.splitlines():
        match = PROVENANCE_RE.match(line)
        if match is not None:
            result[match.group("key")] = match.group("value")
    return result


def _occurrences(text: str, mention: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in re.finditer(re.escape(mention), text)]


def find_uncovered_label_occurrences(
    text: str,
    entities: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Find repeated mentions not covered by any labeled span of the same type."""

    labeled_mentions = sorted(
        {
            (str(entity.get("type", "")), str(entity.get("text", "")))
            for entity in entities
            if isinstance(entity.get("text"), str) and entity.get("text")
        }
    )
    uncovered: list[dict[str, Any]] = []
    for entity_type, mention in labeled_mentions:
        same_type_spans = [
            tuple(entity["position"])
            for entity in entities
            if entity.get("type") == entity_type
            and isinstance(entity.get("position"), list)
            and len(entity["position"]) == 2
        ]
        missing_positions = [
            [start, end]
            for start, end in _occurrences(text, mention)
            if not any(
                labeled_start <= start and end <= labeled_end
                for labeled_start, labeled_end in same_type_spans
            )
        ]
        if missing_positions:
            uncovered.append(
                {
                    "text": mention,
                    "type": entity_type,
                    "uncovered_positions": missing_positions,
                }
            )
    return uncovered


def _context_score(text: str, start: int, assertions: tuple[str, ...]) -> int:
    prefix = text[max(0, start - 140) : start]
    local_prefix = re.split(r"[.;\n]", prefix)[-1]
    family = bool(FAMILY_CUE_RE.search(local_prefix))
    historical = bool(HISTORY_CUE_RE.search(local_prefix))
    negated = bool(NEGATION_CUE_RE.search(local_prefix[-60:]))
    score = 0
    if IS_FAMILY in assertions:
        score += 100 if family else -30
    elif family:
        score -= 20
    if IS_HISTORICAL in assertions:
        score += 100 if historical else -30
    elif historical:
        score -= 15
    if IS_NEGATED in assertions:
        score += 100 if negated else -30
    elif negated:
        score -= 15
    return score


def _align_specs(
    document_id: str,
    text: str,
    specs: Sequence[DraftEntitySpec],
    issues: list[DraftIssue],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    used: list[tuple[int, int]] = []
    entities: list[dict[str, Any]] = []
    candidate_specs: list[dict[str, Any]] = []

    for spec in specs:
        candidates = _occurrences(text, spec.text)
        if not candidates:
            issues.append(
                DraftIssue(
                    "error",
                    "entity_not_substring",
                    document_id,
                    f"{spec.text!r} is absent from document text",
                )
            )
            continue
        ranked = sorted(
            candidates,
            key=lambda span: (
                any(span[0] < end and start < span[1] for start, end in used),
                -_context_score(text, span[0], spec.assertions),
                span[0],
            ),
        )
        start, end = ranked[0]
        if any(start < used_end and used_start < end for used_start, used_end in used):
            issues.append(
                DraftIssue(
                    "error",
                    "entity_overlap",
                    document_id,
                    f"could not align {spec.text!r} without overlapping another label",
                )
            )
            continue
        used.append((start, end))
        entity = {
            "text": spec.text,
            "type": spec.type,
            "candidates": [],
            "assertions": list(spec.assertions),
            "position": [start, end],
        }
        entities.append(entity)
        if spec.type in CANDIDATE_ENTITY_TYPES:
            candidate_specs.append(
                {
                    "document_id": document_id,
                    "text": spec.text,
                    "type": spec.type,
                    "position": [start, end],
                    "raw_candidate": spec.raw_candidate,
                    "review_status": "needs_expert_review",
                }
            )

    entities.sort(key=lambda value: (value["position"][0], value["position"][1], value["type"]))
    for item in find_uncovered_label_occurrences(text, entities):
        issues.append(
            DraftIssue(
                "warning",
                "possible_unlabeled_occurrence",
                document_id,
                f"{item['text']!r}: uncovered positions {item['uncovered_positions']}",
            )
        )
    for validation_issue in validate_output_entities(entities, text):
        issues.append(
            DraftIssue(
                "error",
                "entity_schema",
                document_id,
                f"{validation_issue.path}: {validation_issue.message}",
            )
        )
    return entities, candidate_specs


def parse_draft_batch(raw_text: str) -> tuple[list[DraftDocument], list[DraftIssue]]:
    matches = list(DOCUMENT_RE.finditer(raw_text))
    global_issues: list[DraftIssue] = []
    if not matches:
        return [], [DraftIssue("error", "no_documents", None, "no Mã document markers found")]

    documents: list[DraftDocument] = []
    seen_ids: set[str] = set()
    for index, match in enumerate(matches):
        document_id = match.group("id")
        if document_id in seen_ids:
            global_issues.append(
                DraftIssue("error", "duplicate_document_id", document_id, document_id)
            )
            continue
        seen_ids.add(document_id)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_text)
        block = raw_text[match.end() : end].strip().removesuffix("---").strip()
        issues: list[DraftIssue] = []
        try:
            text, entity_section, provenance_section = _split_sections(document_id, block)
        except ValueError as exc:
            global_issues.append(DraftIssue("error", "missing_section", document_id, str(exc)))
            continue
        specs = _parse_entity_specs(document_id, entity_section, issues)
        provenance = _parse_provenance(provenance_section)
        if provenance.get("generation_status") != "llm_assisted_draft":
            issues.append(
                DraftIssue(
                    "error",
                    "invalid_generation_status",
                    document_id,
                    "generation_status must remain llm_assisted_draft",
                )
            )
        for field in ("template_family", "document_style", "concept_families"):
            if not provenance.get(field):
                issues.append(
                    DraftIssue("error", "missing_provenance", document_id, field)
                )
        entities, candidate_specs = _align_specs(document_id, text, specs, issues)
        documents.append(
            DraftDocument(
                document_id=document_id,
                text=text,
                entities=entities,
                provenance=provenance,
                candidate_specs=candidate_specs,
                issues=issues,
            )
        )
    return documents, global_issues


def _reference_mentions(reference_roots: Sequence[Path]) -> set[tuple[str, str]]:
    mentions: set[tuple[str, str]] = set()
    for root in reference_roots:
        for label_path in (root / "labels").glob("*.json"):
            entities = read_json(label_path)
            if not isinstance(entities, list):
                continue
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                normalized = normalize_term(str(entity.get("text", "")))
                if normalized:
                    mentions.add((str(entity.get("type", "")), normalized))
    return mentions


def _candidate_queue(
    documents: Sequence[DraftDocument],
    *,
    icd_index: Path,
    rxnorm_index: Path,
) -> list[dict[str, Any]]:
    queue: list[dict[str, Any]] = []
    with KnowledgeBaseIndex(icd_index) as icd, KnowledgeBaseIndex(rxnorm_index) as rxnorm:
        for document in documents:
            for item in document.candidate_specs:
                index = icd if item["type"] == DIAGNOSIS else rxnorm
                matches = index.retrieve(item["text"], limit=5, min_score=0.0)
                queue.append(
                    {
                        **item,
                        "retrieval_candidates": [
                            {
                                "code": match.code,
                                "preferred_name": match.preferred_name,
                                "matched_alias": match.matched_alias,
                                "score": round(match.score, 6),
                                "match_type": match.match_type,
                            }
                            for match in matches
                        ],
                    }
                )
    return queue


def export_draft_batch(
    source_path: str | Path,
    output_root: str | Path,
    *,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    reference_roots: Sequence[str | Path],
    force: bool = False,
) -> dict[str, Any]:
    source = Path(source_path)
    target = Path(output_root)
    if target.exists() and any(target.iterdir()) and not force:
        raise FileExistsError(f"refusing to replace non-empty {target}; pass force=True")
    raw_text = source.read_text(encoding="utf-8")
    documents, global_issues = parse_draft_batch(raw_text)
    all_issues = [*global_issues, *(issue for document in documents for issue in document.issues)]
    valid_documents = [
        document
        for document in documents
        if not any(issue.severity == "error" for issue in document.issues)
    ]

    input_root = target / "input"
    labels_root = target / "labels"
    input_root.mkdir(parents=True, exist_ok=True)
    labels_root.mkdir(parents=True, exist_ok=True)
    for document in valid_documents:
        (input_root / f"{document.document_id}.txt").write_text(
            document.text + "\n", encoding="utf-8"
        )
        write_json(labels_root / f"{document.document_id}.json", document.entities)
    (target / "draft_provenance.jsonl").write_text(
        "".join(
            json.dumps(
                {"document_id": document.document_id, **document.provenance},
                ensure_ascii=False,
            )
            + "\n"
            for document in valid_documents
        ),
        encoding="utf-8",
    )

    queue = _candidate_queue(
        valid_documents,
        icd_index=Path(icd_index),
        rxnorm_index=Path(rxnorm_index),
    )
    write_json(target / "candidate_review_queue.json", queue)

    reference_mentions = _reference_mentions([Path(value) for value in reference_roots])
    overlap_mentions = sorted(
        {
            (entity["type"], normalize_term(entity["text"]))
            for document in valid_documents
            for entity in document.entities
        }.intersection(reference_mentions)
    )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    report: dict[str, Any] = {
        "report_version": 1,
        "source_file": str(source).replace("\\", "/"),
        "source_sha256": source_hash,
        "document_count": len(documents),
        "exported_document_count": len(valid_documents),
        "excluded_document_ids": [
            document.document_id for document in documents if document not in valid_documents
        ],
        "entity_count": sum(len(document.entities) for document in valid_documents),
        "candidate_review_count": len(queue),
        "candidate_labels_complete": False,
        "eligible_for_manual_holdout": False,
        "eligible_for_extraction_evaluation": bool(valid_documents),
        "reference_exact_mention_overlap_count": len(overlap_mentions),
        "reference_exact_mention_overlaps": [
            {"type": entity_type, "normalized_text": text}
            for entity_type, text in overlap_mentions
        ],
        "error_count": sum(issue.severity == "error" for issue in all_issues),
        "warning_count": sum(issue.severity == "warning" for issue in all_issues),
        "issues": [issue.to_dict() for issue in all_issues],
    }
    write_json(target / "audit_report.json", report)
    write_json(
        target / "dataset_metadata.json",
        {
            "dataset_role": "synthetic_robustness_draft",
            "dataset_version": "llm_drafts_v1",
            "source_provenance": "llm_assisted_draft_from_benh_txt",
            "source_sha256": source_hash,
            "document_count": len(valid_documents),
            "entity_count": report["entity_count"],
            "candidate_labels_complete": False,
            "eligible_for_manual_holdout": False,
            "allowed_uses": ["extraction_robustness_audit", "human_revision_queue"],
            "forbidden_uses": ["manual_holdout", "candidate_accuracy_claim"],
        },
    )
    return report
