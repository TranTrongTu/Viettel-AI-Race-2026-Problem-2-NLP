"""Human-review gate for promoting LLM drafts into a sealed holdout."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from clinical_concepts.evaluation.draft_batch import find_uncovered_label_occurrences
from clinical_concepts.evaluation.holdout import _load_reference_fingerprints
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.knowledge_base import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES, DIAGNOSIS, LAB_RESULT, MEDICATION
from clinical_concepts.validator import validate_output_entities


ERROR = "error"
WARNING = "warning"
LLM_REVIEW_SOURCE_TYPE = "llm_assisted_human_adjudicated"
TRIAGE_VERSION = "candidate_triage_v1"


@dataclass(frozen=True, slots=True)
class ReviewIssue:
    severity: str
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _issue(
    issues: list[ReviewIssue],
    code: str,
    path: str,
    message: str,
    *,
    severity: str = ERROR,
) -> None:
    issues.append(ReviewIssue(severity, code, path, message))


def _read_json_list(path: Path, issues: list[ReviewIssue]) -> list[dict[str, Any]]:
    try:
        value = read_json(path)
    except Exception as exc:
        _issue(issues, "invalid_json", str(path), str(exc))
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        _issue(issues, "invalid_json_shape", str(path), "expected a list of objects")
        return []
    return value


def _read_jsonl_by_id(path: Path, issues: list[ReviewIssue]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        _issue(issues, "provenance_missing", str(path), "draft provenance is required")
        return records
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            _issue(issues, "provenance_invalid_json", location, str(exc))
            continue
        document_id = value.get("document_id") if isinstance(value, dict) else None
        if not isinstance(document_id, str) or not document_id:
            _issue(issues, "provenance_missing_id", location, "document_id is required")
            continue
        if document_id in records:
            _issue(issues, "provenance_duplicate_id", location, document_id)
            continue
        records[document_id] = value
    return records


def _record_map(
    records: Sequence[dict[str, Any]],
    *,
    path: Path,
    issues: list[ReviewIssue],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for index, record in enumerate(records):
        document_id = record.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            _issue(issues, "review_missing_id", f"{path}:$[{index}]", "document_id is required")
            continue
        if document_id in result:
            _issue(issues, "review_duplicate_id", f"{path}:$[{index}]", document_id)
            continue
        result[document_id] = record
    return result


def _decision_key(value: dict[str, Any]) -> tuple[str, str, int, int] | None:
    document_id = value.get("document_id")
    entity_type = value.get("type")
    position = value.get("position")
    if (
        not isinstance(document_id, str)
        or not isinstance(entity_type, str)
        or not isinstance(position, list)
        or len(position) != 2
        or not all(isinstance(item, int) for item in position)
    ):
        return None
    return document_id, entity_type, position[0], position[1]


def _parse_list_field(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return []
    stripped = value.strip()
    if stripped.startswith("[") and stripped.endswith("]"):
        stripped = stripped[1:-1]
    return [item.strip().strip('"\'') for item in stripped.split(",") if item.strip()]


def prepare_holdout_review(
    draft_root: str | Path,
    review_root: str | Path,
) -> dict[str, Any]:
    """Create an editable review workspace without promoting any document."""

    source = Path(draft_root)
    target = Path(review_root)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"refusing to replace non-empty review workspace: {target}")

    metadata = read_json(source / "dataset_metadata.json")
    if not isinstance(metadata, dict) or metadata.get("dataset_role") != "synthetic_robustness_draft":
        raise ValueError("source must be a synthetic_robustness_draft dataset")
    queue = read_json(source / "candidate_review_queue.json")
    if not isinstance(queue, list) or not all(isinstance(item, dict) for item in queue):
        raise ValueError("candidate_review_queue.json must be a list of objects")

    input_paths = iter_input_files(source / "input")
    labels_by_id = {path.stem: path for path in (source / "labels").glob("*.json")}
    if {path.stem for path in input_paths} != set(labels_by_id):
        raise ValueError("draft input/label identifiers do not match")

    (target / "input").mkdir(parents=True, exist_ok=True)
    (target / "labels").mkdir(parents=True, exist_ok=True)
    for input_path in input_paths:
        shutil.copyfile(input_path, target / "input" / input_path.name)
        shutil.copyfile(labels_by_id[input_path.stem], target / "labels" / f"{input_path.stem}.json")
    shutil.copyfile(source / "draft_provenance.jsonl", target / "draft_provenance.jsonl")

    decisions = [
        {
            **item,
            "decision_status": "pending",
            "selected_candidates": [],
            "adjudicator_id": None,
            "adjudication_notes": "",
        }
        for item in queue
    ]
    write_json(target / "candidate_decisions.json", decisions)
    write_json(
        target / "document_reviews.json",
        [
            {
                "document_id": input_path.stem,
                "review_status": "pending",
                "completeness_confirmed": False,
                "span_type_assertion_confirmed": False,
                "source_independence_confirmed": False,
                "split_review_status": "pending",
                "annotator_id": None,
                "reviewer_id": None,
                "review_notes": "",
            }
            for input_path in input_paths
        ],
    )
    review_metadata = {
        "dataset_role": "holdout_review_workspace",
        "dataset_version": "llm_holdout_review_v1",
        "source_dataset_version": metadata.get("dataset_version"),
        "source_sha256": metadata.get("source_sha256"),
        "source_provenance": metadata.get("source_provenance"),
        "status": "awaiting_human_review",
        "document_count": len(input_paths),
        "candidate_decision_count": len(decisions),
        "eligible_for_promotion": False,
        "public_test_used": False,
        "shadow_data_used": False,
    }
    write_json(target / "dataset_metadata.json", review_metadata)
    (target / "README.md").write_text(
        """# LLM holdout review v1

This is an editable human-review workspace, not a holdout and not training data.

1. Review every note and edit `labels/NNNN.json` until all entities are complete.
2. Set each record in `document_reviews.json` to `review_status: approved`, set all
   three confirmation fields, and provide two distinct pseudonymous human IDs.
3. Adjudicate every diagnosis/medication in `candidate_decisions.json`; set
   `decision_status: adjudicated`, choose only verified local-KB codes, and add
   `adjudicator_id` plus notes.
4. Run `scripts/triage_llm_holdout_review.py` to add non-binding system
   proposals. These proposals never count as human adjudication.
5. Run `scripts/validate_llm_holdout_review.py`. Do not promote while it reports
   blockers.
6. Run `scripts/promote_llm_holdout_review.py` only after the report is clean.

Reviewers must not inspect public or shadow test data. Common mention overlap is
reported as a warning; duplicate documents, template families, and ICD/RxNorm
concept overlap with train/dev are blocking errors.
""",
        encoding="utf-8",
    )
    return review_metadata


def _candidate_triage(
    decision: dict[str, Any],
    *,
    high_score: float,
    minimum_margin: float,
) -> tuple[str, list[str], str]:
    candidates = decision.get("retrieval_candidates")
    if not isinstance(candidates, list) or not candidates:
        return "missing_retrieval", [], "no local-KB candidate was retrieved"

    valid = [
        item
        for item in candidates
        if isinstance(item, dict)
        and isinstance(item.get("code"), str)
        and isinstance(item.get("score"), int | float)
    ]
    if not valid:
        return "missing_retrieval", [], "retrieval candidates have invalid structure"

    top = valid[0]
    if len(valid) == 1 and top.get("match_type") == "exact":
        return "exact_single", [top["code"]], "one exact normalized alias match"
    if top.get("match_type") == "exact":
        return (
            "exact_ambiguous",
            [],
            "multiple concepts share the exact normalized alias",
        )

    second_score = float(valid[1]["score"]) if len(valid) > 1 else 0.0
    margin = float(top["score"]) - second_score
    if float(top["score"]) >= high_score and margin >= minimum_margin:
        return (
            "lexical_high_margin",
            [top["code"]],
            f"top lexical score={float(top['score']):.6f}, margin={margin:.6f}",
        )
    return (
        "manual_required",
        [],
        f"lexical retrieval is ambiguous; top score={float(top['score']):.6f}, margin={margin:.6f}",
    )


def triage_holdout_review(
    review_root: str | Path,
    report_path: str | Path,
    *,
    high_score: float = 0.85,
    minimum_margin: float = 0.15,
) -> dict[str, Any]:
    """Attach non-binding system proposals without changing human decisions."""

    if not 0.0 <= high_score <= 1.0:
        raise ValueError("high_score must be between 0 and 1")
    if not 0.0 <= minimum_margin <= 1.0:
        raise ValueError("minimum_margin must be between 0 and 1")

    root = Path(review_root)
    decisions_path = root / "candidate_decisions.json"
    decisions = read_json(decisions_path)
    if not isinstance(decisions, list) or not all(isinstance(item, dict) for item in decisions):
        raise ValueError("candidate_decisions.json must be a list of objects")

    tier_counts: Counter[str] = Counter()
    type_tier_counts: Counter[tuple[str, str]] = Counter()
    document_tiers: dict[str, Counter[str]] = {}
    for decision in decisions:
        tier, proposals, reason = _candidate_triage(
            decision,
            high_score=high_score,
            minimum_margin=minimum_margin,
        )
        decision.update(
            {
                "system_triage_version": TRIAGE_VERSION,
                "system_triage_tier": tier,
                "system_proposed_candidates": proposals,
                "system_triage_reason": reason,
            }
        )
        tier_counts[tier] += 1
        type_tier_counts[(str(decision.get("type", "")), tier)] += 1
        document_id = str(decision.get("document_id", ""))
        document_tiers.setdefault(document_id, Counter())[tier] += 1

    write_json(decisions_path, decisions)

    document_summaries: list[dict[str, Any]] = []
    for input_path in iter_input_files(root / "input"):
        labels = read_json(root / "labels" / f"{input_path.stem}.json")
        if not isinstance(labels, list):
            raise ValueError(f"labels/{input_path.stem}.json must be a list")
        type_counts = Counter(
            str(entity.get("type", "")) for entity in labels if isinstance(entity, dict)
        )
        document_summaries.append(
            {
                "document_id": input_path.stem,
                "entity_count": len(labels),
                "entity_type_counts": dict(sorted(type_counts.items())),
                "candidate_count": sum(document_tiers.get(input_path.stem, {}).values()),
                "candidate_tier_counts": dict(
                    sorted(document_tiers.get(input_path.stem, {}).items())
                ),
            }
        )

    report = {
        "report_version": 1,
        "triage_version": TRIAGE_VERSION,
        "review_root": str(root).replace("\\", "/"),
        "policy": {
            "high_score": high_score,
            "minimum_margin": minimum_margin,
            "binding": False,
            "changes_human_decision_status": False,
        },
        "summary": {
            "candidate_count": len(decisions),
            "system_proposal_count": sum(
                bool(item.get("system_proposed_candidates")) for item in decisions
            ),
            "human_adjudicated_count": sum(
                item.get("decision_status") == "adjudicated" for item in decisions
            ),
            "tier_counts": dict(sorted(tier_counts.items())),
            "type_tier_counts": [
                {"type": entity_type, "tier": tier, "count": count}
                for (entity_type, tier), count in sorted(type_tier_counts.items())
            ],
        },
        "documents": document_summaries,
    }
    write_json(report_path, report)

    metadata_path = root / "dataset_metadata.json"
    metadata = read_json(metadata_path)
    if isinstance(metadata, dict):
        metadata["candidate_triage"] = {
            "version": TRIAGE_VERSION,
            "report": str(report_path).replace("\\", "/"),
            "system_proposal_count": report["summary"]["system_proposal_count"],
            "human_adjudicated_count": report["summary"]["human_adjudicated_count"],
        }
        write_json(metadata_path, metadata)
    return report


def _known_codes(index: KnowledgeBaseIndex, codes: set[str]) -> set[str]:
    known: set[str] = set()
    ordered = sorted(codes)
    for start in range(0, len(ordered), 900):
        chunk = ordered[start : start + 900]
        if not chunk:
            continue
        placeholders = ",".join("?" for _ in chunk)
        rows = index.connection.execute(
            f"SELECT code FROM concepts WHERE code IN ({placeholders})", chunk
        ).fetchall()
        known.update(str(row["code"]) for row in rows)
    return known


def validate_holdout_review(
    review_root: str | Path,
    *,
    reference_roots: Sequence[str | Path],
    icd_index: str | Path,
    rxnorm_index: str | Path,
) -> dict[str, Any]:
    """Validate human review, candidate decisions, and split isolation."""

    root = Path(review_root)
    issues: list[ReviewIssue] = []
    metadata = read_json(root / "dataset_metadata.json")
    if not isinstance(metadata, dict) or metadata.get("dataset_role") != "holdout_review_workspace":
        _issue(issues, "metadata_role", str(root / "dataset_metadata.json"), "invalid review role")
        metadata = {}
    if metadata.get("public_test_used") is not False or metadata.get("shadow_data_used") is not False:
        _issue(issues, "forbidden_source", str(root), "public/shadow flags must be false")

    input_paths = iter_input_files(root / "input")
    input_by_id = {path.stem: path for path in input_paths}
    labels_by_id = {path.stem: path for path in (root / "labels").glob("*.json")}
    for document_id in sorted(set(input_by_id) - set(labels_by_id)):
        _issue(issues, "missing_label", f"input/{document_id}.txt", "matching label is required")
    for document_id in sorted(set(labels_by_id) - set(input_by_id)):
        _issue(issues, "orphan_label", f"labels/{document_id}.json", "matching input is required")

    provenance = _read_jsonl_by_id(root / "draft_provenance.jsonl", issues)
    review_records = _record_map(
        _read_json_list(root / "document_reviews.json", issues),
        path=root / "document_reviews.json",
        issues=issues,
    )
    decisions = _read_json_list(root / "candidate_decisions.json", issues)
    decision_by_key: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for index, decision in enumerate(decisions):
        key = _decision_key(decision)
        if key is None:
            _issue(issues, "candidate_decision_key", f"candidate_decisions.json:$[{index}]", "invalid key")
            continue
        if key in decision_by_key:
            _issue(issues, "candidate_decision_duplicate", f"candidate_decisions.json:$[{index}]", str(key))
            continue
        decision_by_key[key] = decision

    references = _load_reference_fingerprints([Path(value) for value in reference_roots])
    selected_codes: dict[str, set[str]] = {DIAGNOSIS: set(), MEDICATION: set()}
    selected_concepts: set[tuple[str, str]] = set()
    holdout_mentions: set[tuple[str, str]] = set()
    expected_decision_keys: set[tuple[str, str, int, int]] = set()
    promoted_labels: dict[str, list[dict[str, Any]]] = {}
    approved_documents = 0
    adjudicated_decisions = 0
    uncovered_count = 0

    for document_id in sorted(input_by_id):
        review = review_records.get(document_id)
        if review is None:
            _issue(issues, "document_review_missing", f"document_reviews:{document_id}", "review record required")
        else:
            required_flags = (
                "completeness_confirmed",
                "span_type_assertion_confirmed",
                "source_independence_confirmed",
            )
            if review.get("review_status") != "approved" or any(review.get(flag) is not True for flag in required_flags):
                _issue(issues, "document_review_pending", f"document_reviews:{document_id}", "approval and all confirmations are required")
            elif review.get("split_review_status") != "approved":
                _issue(issues, "split_review_pending", f"document_reviews:{document_id}", "split review must be approved")
            else:
                annotator = review.get("annotator_id")
                reviewer = review.get("reviewer_id")
                if not isinstance(annotator, str) or not annotator.strip() or not isinstance(reviewer, str) or not reviewer.strip():
                    _issue(issues, "human_reviewer_missing", f"document_reviews:{document_id}", "annotator_id and reviewer_id are required")
                elif annotator == reviewer:
                    _issue(issues, "two_person_review", f"document_reviews:{document_id}", "annotator and reviewer must be distinct")
                else:
                    approved_documents += 1

        source_record = provenance.get(document_id)
        if source_record is None:
            _issue(issues, "provenance_missing_document", f"draft_provenance:{document_id}", "record required")
        elif source_record.get("generation_status") != "llm_assisted_draft":
            _issue(issues, "provenance_generation_status", f"draft_provenance:{document_id}", "must remain llm_assisted_draft")

        label_path = labels_by_id.get(document_id)
        if label_path is None:
            continue
        text = read_input_text(input_by_id[document_id])
        entities = _read_json_list(label_path, issues)
        for validation_issue in validate_output_entities(entities, text):
            _issue(issues, "entity_schema", f"{label_path}:{validation_issue.path}", validation_issue.message)
        uncovered = find_uncovered_label_occurrences(text, entities)
        uncovered_count += sum(len(item["uncovered_positions"]) for item in uncovered)
        for item in uncovered:
            _issue(
                issues,
                "uncovered_labeled_mention",
                str(label_path),
                f"{item['type']} {item['text']!r} is uncovered at {item['uncovered_positions']}",
            )

        output_entities: list[dict[str, Any]] = []
        for entity in entities:
            output_entity = dict(entity)
            entity_type = str(entity.get("type", ""))
            position = entity.get("position")
            if entity_type != LAB_RESULT:
                mention = normalize_term(str(entity.get("text", "")))
                if mention:
                    holdout_mentions.add((entity_type, mention))
            if entity_type in CANDIDATE_ENTITY_TYPES and isinstance(position, list) and len(position) == 2:
                key = (document_id, entity_type, position[0], position[1])
                expected_decision_keys.add(key)
                decision = decision_by_key.get(key)
                if decision is None:
                    _issue(issues, "candidate_decision_missing", str(label_path), str(key))
                    output_entity["candidates"] = []
                else:
                    selected = decision.get("selected_candidates")
                    adjudicator = decision.get("adjudicator_id")
                    if (
                        decision.get("decision_status") != "adjudicated"
                        or not isinstance(selected, list)
                        or not selected
                        or not all(isinstance(code, str) and code.strip() for code in selected)
                        or not isinstance(adjudicator, str)
                        or not adjudicator.strip()
                    ):
                        _issue(issues, "candidate_decision_pending", "candidate_decisions.json", str(key))
                        output_entity["candidates"] = []
                    else:
                        unique_codes = list(dict.fromkeys(selected))
                        output_entity["candidates"] = unique_codes
                        selected_codes[entity_type].update(unique_codes)
                        selected_concepts.update((entity_type, code) for code in unique_codes)
                        adjudicated_decisions += 1
            output_entities.append(output_entity)
        promoted_labels[document_id] = output_entities

    for key in sorted(set(decision_by_key) - expected_decision_keys):
        _issue(issues, "candidate_decision_orphan", "candidate_decisions.json", str(key))

    with KnowledgeBaseIndex(icd_index) as icd, KnowledgeBaseIndex(rxnorm_index) as rxnorm:
        known_icd = _known_codes(icd, selected_codes[DIAGNOSIS])
        known_rxnorm = _known_codes(rxnorm, selected_codes[MEDICATION])
    for entity_type, requested, known in (
        (DIAGNOSIS, selected_codes[DIAGNOSIS], known_icd),
        (MEDICATION, selected_codes[MEDICATION], known_rxnorm),
    ):
        for code in sorted(requested - known):
            _issue(issues, "candidate_unknown_code", str(root), f"{entity_type} {code!r} is absent from the local KB")

    for document_id, path in input_by_id.items():
        normalized = normalize_term(read_input_text(path))
        if normalized and normalized in references["documents"]:
            _issue(issues, "split_duplicate_document", str(path), "duplicates train/dev after normalization")
    template_families = {
        str(record.get("template_family"))
        for record in provenance.values()
        if isinstance(record.get("template_family"), str)
    }
    for template in sorted(template_families.intersection(references["template_families"])):
        _issue(issues, "split_template_overlap", "draft_provenance.jsonl", template)
    for entity_type, code in sorted(selected_concepts.intersection(references["candidate_concepts"])):
        _issue(issues, "split_candidate_concept_overlap", str(root), f"{entity_type} code {code!r} occurs in train/dev")
    mention_overlaps = sorted(holdout_mentions.intersection(references["mentions"]))
    for entity_type, mention in mention_overlaps:
        _issue(issues, "split_mention_overlap", str(root), f"{entity_type} mention {mention!r} occurs in train/dev", severity=WARNING)

    error_count = sum(issue.severity == ERROR for issue in issues)
    warning_count = sum(issue.severity == WARNING for issue in issues)
    report = {
        "report_version": 1,
        "review_root": str(root).replace("\\", "/"),
        "summary": {
            "document_count": len(input_paths),
            "approved_document_count": approved_documents,
            "candidate_entity_count": len(expected_decision_keys),
            "adjudicated_candidate_count": adjudicated_decisions,
            "uncovered_occurrence_count": uncovered_count,
            "error_count": error_count,
            "warning_count": warning_count,
        },
        "ready_to_promote": bool(input_paths) and error_count == 0,
        "issues": [issue.to_dict() for issue in issues],
        "promoted_labels": promoted_labels,
    }
    return report


def promote_reviewed_holdout(
    review_root: str | Path,
    holdout_root: str | Path,
    *,
    reference_roots: Sequence[str | Path],
    icd_index: str | Path,
    rxnorm_index: str | Path,
    validation_report_path: str | Path,
) -> dict[str, Any]:
    """Promote a fully reviewed workspace while preserving LLM provenance."""

    review = Path(review_root)
    holdout = Path(holdout_root)
    report = validate_holdout_review(
        review,
        reference_roots=reference_roots,
        icd_index=icd_index,
        rxnorm_index=rxnorm_index,
    )
    report_without_labels = {key: value for key, value in report.items() if key != "promoted_labels"}
    write_json(validation_report_path, report_without_labels)
    if not report["ready_to_promote"]:
        raise ValueError(
            f"review failed {report['summary']['error_count']} promotion gates; "
            f"see {validation_report_path}"
        )

    metadata_path = holdout / "dataset_metadata.json"
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict) or metadata.get("dataset_role") != "manual_holdout":
        raise ValueError("promotion target must be a manual_holdout dataset")
    if metadata.get("sealed") is not False:
        raise ValueError("cannot promote into a sealed holdout")

    input_paths = iter_input_files(review / "input")
    target_ids = {path.stem for path in iter_input_files(holdout / "input")}
    source_ids = {path.stem for path in input_paths}
    collisions = sorted(target_ids.intersection(source_ids))
    if collisions:
        raise FileExistsError(f"holdout already contains document IDs: {collisions}")

    review_records = {
        item["document_id"]: item for item in read_json(review / "document_reviews.json")
    }
    provenance_issues: list[ReviewIssue] = []
    provenance = _read_jsonl_by_id(review / "draft_provenance.jsonl", provenance_issues)
    if provenance_issues:
        raise ValueError("draft provenance changed after validation")
    review_metadata = read_json(review / "dataset_metadata.json")
    source_sha = review_metadata.get("source_sha256") if isinstance(review_metadata, dict) else None

    log_path = holdout / "annotation_log.jsonl"
    existing_log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    new_log_lines: list[str] = []
    for input_path in input_paths:
        document_id = input_path.stem
        source_record = provenance[document_id]
        human_review = review_records[document_id]
        shutil.copyfile(input_path, holdout / "input" / input_path.name)
        write_json(
            holdout / "labels" / f"{document_id}.json",
            report["promoted_labels"][document_id],
        )
        log_record = {
            "document_id": document_id,
            "source_type": LLM_REVIEW_SOURCE_TYPE,
            "source_reference": f"benh.txt#{document_id}; sha256={source_sha}",
            "public_test_used": False,
            "shadow_data_used": False,
            "template_family": source_record.get("template_family"),
            "document_style": source_record.get("document_style"),
            "concept_families": _parse_list_field(source_record.get("concept_families")),
            "generator_id": "llm_draft_generator",
            "generation_status": "llm_assisted_draft_human_adjudicated",
            "annotator_ids": [human_review["annotator_id"]],
            "reviewer_ids": [human_review["reviewer_id"]],
            "review_notes": human_review.get("review_notes", ""),
        }
        new_log_lines.append(json.dumps(log_record, ensure_ascii=False) + "\n")
    log_path.write_text(existing_log + "".join(new_log_lines), encoding="utf-8")

    all_labels = [
        read_json(path) for path in sorted((holdout / "labels").glob("*.json"))
    ]
    metadata.update(
        {
            "source_provenance": "mixed_manual_and_llm_assisted_human_adjudicated",
            "document_count": len(iter_input_files(holdout / "input")),
            "entity_count": sum(len(value) for value in all_labels if isinstance(value, list)),
            "candidate_labels_complete": True,
            "status": "collecting_review_complete",
        }
    )
    write_json(metadata_path, metadata)
    return {
        "promoted_document_count": len(input_paths),
        "holdout_document_count": metadata["document_count"],
        "holdout_entity_count": metadata["entity_count"],
        "validation_report": str(validation_report_path).replace("\\", "/"),
    }
