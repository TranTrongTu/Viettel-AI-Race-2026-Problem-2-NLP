"""Validation and freezing support for independently authored holdouts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import (
    ASSERTION_ENTITY_TYPES,
    CANDIDATE_ENTITY_TYPES,
    DIAGNOSIS,
    LAB_RESULT,
    MEDICATION,
)
from clinical_concepts.validator import validate_output_entities


ERROR = "error"
WARNING = "warning"
PROTECTED_PATH_PARTS = frozenset(
    {"public_audit", "shadow_private", "shadow_compromised_v1"}
)
LLM_REVIEW_SOURCE_TYPE = "llm_assisted_human_adjudicated"
ALLOWED_SOURCE_TYPES = frozenset(
    {"manually_authored", "external_permitted", LLM_REVIEW_SOURCE_TYPE}
)


@dataclass(frozen=True, slots=True)
class HoldoutIssue:
    severity: str
    code: str
    path: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def _issue(
    issues: list[HoldoutIssue],
    code: str,
    path: str,
    message: str,
    *,
    severity: str = ERROR,
) -> None:
    issues.append(HoldoutIssue(severity, code, path, message))


def _is_protected_path(path: Path) -> bool:
    return bool(PROTECTED_PATH_PARTS.intersection(part.casefold() for part in path.parts))


def _read_metadata(path: Path, issues: list[HoldoutIssue]) -> dict[str, Any]:
    try:
        value = read_json(path)
    except Exception as exc:
        _issue(issues, "metadata_invalid", str(path), f"cannot read metadata: {exc}")
        return {}
    if not isinstance(value, dict):
        _issue(issues, "metadata_invalid", str(path), "metadata must be one JSON object")
        return {}
    return value


def _read_annotation_log(
    path: Path,
    issues: list[HoldoutIssue],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        _issue(issues, "annotation_log_missing", str(path), "annotation log is required")
        return records

    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw_line.strip():
            continue
        location = f"{path}:{line_number}"
        try:
            value = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            _issue(issues, "annotation_log_invalid_json", location, str(exc))
            continue
        if not isinstance(value, dict):
            _issue(issues, "annotation_log_invalid_record", location, "record must be an object")
            continue
        document_id = value.get("document_id")
        if not isinstance(document_id, str) or not document_id:
            _issue(issues, "annotation_log_missing_id", location, "document_id is required")
            continue
        if document_id in records:
            _issue(
                issues,
                "annotation_log_duplicate_id",
                location,
                f"duplicate document_id {document_id!r}",
            )
            continue
        records[document_id] = value
    return records


def _validate_provenance_record(
    document_id: str,
    record: dict[str, Any],
    issues: list[HoldoutIssue],
) -> None:
    location = f"annotation_log:{document_id}"
    source_type = record.get("source_type")
    if source_type not in ALLOWED_SOURCE_TYPES:
        _issue(
            issues,
            "provenance_source_type",
            location,
            f"source_type must be one of {sorted(ALLOWED_SOURCE_TYPES)}",
        )
    if not isinstance(record.get("source_reference"), str) or not record["source_reference"].strip():
        _issue(issues, "provenance_source_reference", location, "source_reference is required")
    if source_type == "external_permitted":
        license_value = record.get("license_or_permission")
        if not isinstance(license_value, str) or not license_value.strip():
            _issue(
                issues,
                "provenance_external_license",
                location,
                "external data requires license_or_permission",
            )

    for flag in ("public_test_used", "shadow_data_used"):
        if record.get(flag) is not False:
            _issue(issues, "provenance_forbidden_source", location, f"{flag} must be false")

    for field in ("template_family", "document_style"):
        if not isinstance(record.get(field), str) or not record[field].strip():
            _issue(issues, "provenance_missing_split_field", location, f"{field} is required")

    concept_families = record.get("concept_families")
    if (
        not isinstance(concept_families, list)
        or not concept_families
        or not all(isinstance(item, str) and item.strip() for item in concept_families)
    ):
        _issue(
            issues,
            "provenance_concept_families",
            location,
            "concept_families must be a non-empty list of strings",
        )

    author_id = record.get("author_id")
    annotator_ids = record.get("annotator_ids")
    reviewer_ids = record.get("reviewer_ids")
    if source_type != LLM_REVIEW_SOURCE_TYPE and (
        not isinstance(author_id, str) or not author_id.strip()
    ):
        _issue(issues, "provenance_author", location, "author_id is required")
    if source_type == LLM_REVIEW_SOURCE_TYPE:
        generator_id = record.get("generator_id")
        if not isinstance(generator_id, str) or not generator_id.strip():
            _issue(
                issues,
                "provenance_generator",
                location,
                "generator_id is required for LLM-assisted material",
            )
        if record.get("generation_status") != "llm_assisted_draft_human_adjudicated":
            _issue(
                issues,
                "provenance_generation_status",
                location,
                "generation_status must record human adjudication",
            )
    for field, value in (("annotator_ids", annotator_ids), ("reviewer_ids", reviewer_ids)):
        if (
            not isinstance(value, list)
            or not value
            or not all(isinstance(item, str) and item.strip() for item in value)
        ):
            _issue(issues, "provenance_review", location, f"{field} must be non-empty")
    human_people = {
        value
        for value in [
            *( [author_id] if source_type != LLM_REVIEW_SOURCE_TYPE else [] ),
            *(annotator_ids if isinstance(annotator_ids, list) else []),
            *(reviewer_ids if isinstance(reviewer_ids, list) else []),
        ]
        if isinstance(value, str) and value.strip()
    }
    if len(human_people) < 2:
        _issue(
            issues,
            "provenance_two_person_review",
            location,
            "at least two distinct humans must author, annotate, or review the document",
        )


def _load_known_codes(
    path: Path,
    expected_vocabulary: str,
    requested_codes: set[str],
    issues: list[HoldoutIssue],
) -> set[str]:
    if not path.is_file():
        _issue(issues, "knowledge_base_missing", str(path), "knowledge-base index not found")
        return set()
    connection = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'vocabulary'"
        ).fetchone()
        try:
            vocabulary = json.loads(str(row[0])) if row is not None else None
        except json.JSONDecodeError:
            vocabulary = row[0] if row is not None else None
        if vocabulary != expected_vocabulary:
            _issue(
                issues,
                "knowledge_base_vocabulary",
                str(path),
                f"expected {expected_vocabulary}, found {vocabulary!r}",
            )
            return set()

        known: set[str] = set()
        ordered = sorted(requested_codes)
        for start in range(0, len(ordered), 900):
            chunk = ordered[start : start + 900]
            if not chunk:
                continue
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT code FROM concepts WHERE code IN ({placeholders})", chunk
            ).fetchall()
            known.update(str(value[0]) for value in rows)
        return known
    except sqlite3.Error as exc:
        _issue(issues, "knowledge_base_invalid", str(path), str(exc))
        return set()
    finally:
        connection.close()


def _load_reference_fingerprints(reference_roots: Sequence[Path]) -> dict[str, set[Any]]:
    fingerprints: dict[str, set[Any]] = {
        "documents": set(),
        "mentions": set(),
        "candidate_concepts": set(),
        "template_families": set(),
        "concept_partitions": set(),
    }
    for root in reference_roots:
        metadata_path = root / "dataset_metadata.json"
        if metadata_path.is_file():
            metadata = read_json(metadata_path)
            if isinstance(metadata, dict):
                template_families = metadata.get("template_families", [])
                if isinstance(template_families, list):
                    fingerprints["template_families"].update(
                        value for value in template_families if isinstance(value, str)
                    )
                concept_partition = metadata.get("concept_partition")
                if isinstance(concept_partition, str):
                    fingerprints["concept_partitions"].add(concept_partition)

        for input_path in iter_input_files(root / "input"):
            fingerprints["documents"].add(normalize_term(read_input_text(input_path)))
        for label_path in sorted((root / "labels").glob("*.json")):
            entities = read_json(label_path)
            if not isinstance(entities, list):
                continue
            for entity in entities:
                if not isinstance(entity, dict):
                    continue
                entity_type = str(entity.get("type", ""))
                if entity_type != LAB_RESULT:
                    mention = normalize_term(str(entity.get("text", "")))
                    if mention:
                        fingerprints["mentions"].add((entity_type, mention))
                candidates = entity.get("candidates", [])
                if entity_type in CANDIDATE_ENTITY_TYPES and isinstance(candidates, list):
                    fingerprints["candidate_concepts"].update(
                        (entity_type, code) for code in candidates if isinstance(code, str)
                    )
    return fingerprints


def validate_manual_holdout(
    holdout_root: str | Path,
    *,
    reference_roots: Sequence[str | Path],
    icd_index: str | Path,
    rxnorm_index: str | Path,
) -> dict[str, Any]:
    """Validate a manual holdout without mutating it."""

    root = Path(holdout_root)
    issues: list[HoldoutIssue] = []
    if _is_protected_path(root):
        _issue(issues, "protected_source_path", str(root), "public/shadow paths are forbidden")

    metadata_path = root / "dataset_metadata.json"
    metadata = _read_metadata(metadata_path, issues)
    if metadata.get("dataset_role") != "manual_holdout":
        _issue(issues, "metadata_role", str(metadata_path), "dataset_role must be manual_holdout")
    if metadata.get("public_test_used") is not False or metadata.get("shadow_data_used") is not False:
        _issue(
            issues,
            "metadata_forbidden_source",
            str(metadata_path),
            "public_test_used and shadow_data_used must both be false",
        )
    if metadata.get("sealed") is not False:
        _issue(issues, "metadata_already_sealed", str(metadata_path), "dataset is already sealed")
    if metadata.get("first_evaluation_at") is not None:
        _issue(
            issues,
            "metadata_already_evaluated",
            str(metadata_path),
            "holdout already records an evaluation time",
        )
    if metadata.get("evaluation_status", "not_run") != "not_run":
        _issue(
            issues,
            "metadata_already_evaluated",
            str(metadata_path),
            "evaluation_status must be not_run before freezing",
        )
    if metadata.get("evaluation_run_count", 0) != 0:
        _issue(
            issues,
            "metadata_already_evaluated",
            str(metadata_path),
            "evaluation_run_count must be zero before freezing",
        )

    target = metadata.get("target_document_count", {})
    minimum = target.get("minimum") if isinstance(target, dict) else None
    maximum = target.get("maximum") if isinstance(target, dict) else None
    if not isinstance(minimum, int) or not isinstance(maximum, int) or not 1 <= minimum <= maximum:
        _issue(
            issues,
            "metadata_target_count",
            str(metadata_path),
            "target_document_count must contain integer minimum/maximum",
        )
        minimum, maximum = 30, 50

    concept_partition = metadata.get("concept_partition")
    if not isinstance(concept_partition, str) or not concept_partition.strip():
        _issue(
            issues,
            "metadata_concept_partition",
            str(metadata_path),
            "concept_partition is required",
        )

    input_root = root / "input"
    labels_root = root / "labels"
    input_paths = iter_input_files(input_root)
    input_by_id = {path.stem: path for path in input_paths}
    labels_by_id = {path.stem: path for path in labels_root.glob("*.json")}
    missing_labels = sorted(set(input_by_id) - set(labels_by_id))
    extra_labels = sorted(set(labels_by_id) - set(input_by_id))
    for document_id in missing_labels:
        _issue(
            issues,
            "missing_label",
            str(input_by_id[document_id]),
            f"missing labels/{document_id}.json",
        )
    for document_id in extra_labels:
        _issue(
            issues,
            "orphan_label",
            str(labels_by_id[document_id]),
            f"missing input/{document_id}.txt",
        )
    if not minimum <= len(input_paths) <= maximum:
        _issue(
            issues,
            "document_count_out_of_range",
            str(root),
            f"found {len(input_paths)} documents; expected {minimum}..{maximum}",
        )

    annotation_records = _read_annotation_log(root / "annotation_log.jsonl", issues)
    missing_provenance = sorted(set(input_by_id) - set(annotation_records))
    extra_provenance = sorted(set(annotation_records) - set(input_by_id))
    for document_id in missing_provenance:
        _issue(
            issues,
            "provenance_missing_document",
            f"annotation_log:{document_id}",
            "no provenance record for input document",
        )
    for document_id in extra_provenance:
        _issue(
            issues,
            "provenance_orphan_document",
            f"annotation_log:{document_id}",
            "provenance record has no matching input document",
        )
    for document_id, record in annotation_records.items():
        _validate_provenance_record(document_id, record, issues)

    entities_by_document: dict[str, list[dict[str, Any]]] = {}
    candidate_codes: dict[str, set[str]] = {DIAGNOSIS: set(), MEDICATION: set()}
    missing_candidate_count = 0
    entity_count = 0
    holdout_mentions: set[tuple[str, str]] = set()
    holdout_candidate_concepts: set[tuple[str, str]] = set()
    for document_id in sorted(set(input_by_id).intersection(labels_by_id)):
        text = read_input_text(input_by_id[document_id])
        try:
            entities = read_json(labels_by_id[document_id])
        except Exception as exc:
            _issue(issues, "label_invalid_json", str(labels_by_id[document_id]), str(exc))
            continue
        validation_issues = validate_output_entities(entities, text)
        for validation_issue in validation_issues:
            _issue(
                issues,
                "entity_schema",
                f"{labels_by_id[document_id]}:{validation_issue.path}",
                validation_issue.message,
            )
        if not isinstance(entities, list):
            continue
        valid_entities = [entity for entity in entities if isinstance(entity, dict)]
        entities_by_document[document_id] = valid_entities
        entity_count += len(valid_entities)

        seen: set[tuple[str, int, int]] = set()
        spans: list[tuple[int, int, int]] = []
        for entity_index, entity in enumerate(valid_entities):
            entity_type = str(entity.get("type", ""))
            position = entity.get("position")
            if isinstance(position, list) and len(position) == 2 and all(
                isinstance(value, int) for value in position
            ):
                start, end = position
                key = (entity_type, start, end)
                if key in seen:
                    _issue(
                        issues,
                        "entity_duplicate",
                        f"{labels_by_id[document_id]}:$[{entity_index}]",
                        "duplicate type and position",
                    )
                seen.add(key)
                if 0 <= start < end <= len(text):
                    spans.append((start, end, entity_index))

            assertions = entity.get("assertions", [])
            candidates = entity.get("candidates", [])
            if entity_type not in ASSERTION_ENTITY_TYPES and assertions:
                _issue(
                    issues,
                    "assertion_not_applicable",
                    f"{labels_by_id[document_id]}:$[{entity_index}].assertions",
                    "assertions must be empty for this entity type",
                )
            if isinstance(assertions, list) and len(assertions) != len(set(assertions)):
                _issue(
                    issues,
                    "assertion_duplicate",
                    f"{labels_by_id[document_id]}:$[{entity_index}].assertions",
                    "assertions must be unique",
                )

            if entity_type in CANDIDATE_ENTITY_TYPES:
                if not isinstance(candidates, list) or not candidates:
                    missing_candidate_count += 1
                    status = entity.get("candidate_review_status")
                    suffix = f"; status={status}" if status is not None else ""
                    _issue(
                        issues,
                        "candidate_missing_or_unresolved",
                        f"{labels_by_id[document_id]}:$[{entity_index}].candidates",
                        f"diagnosis/medication requires adjudicated candidates{suffix}",
                    )
                elif len(candidates) != len(set(candidates)):
                    _issue(
                        issues,
                        "candidate_duplicate",
                        f"{labels_by_id[document_id]}:$[{entity_index}].candidates",
                        "candidate codes must be unique",
                    )
                if isinstance(candidates, list):
                    for code in candidates:
                        if isinstance(code, str):
                            candidate_codes[entity_type].add(code)
                            holdout_candidate_concepts.add((entity_type, code))
            elif candidates:
                _issue(
                    issues,
                    "candidate_not_applicable",
                    f"{labels_by_id[document_id]}:$[{entity_index}].candidates",
                    "candidates must be empty for this entity type",
                )

            if entity_type != LAB_RESULT:
                mention = normalize_term(str(entity.get("text", "")))
                if mention:
                    holdout_mentions.add((entity_type, mention))

        spans.sort()
        for previous, current in zip(spans, spans[1:]):
            if current[0] < previous[1]:
                _issue(
                    issues,
                    "entity_overlap",
                    str(labels_by_id[document_id]),
                    f"entities {previous[2]} and {current[2]} overlap",
                )

    known_icd = _load_known_codes(
        Path(icd_index), "ICD10", candidate_codes[DIAGNOSIS], issues
    )
    known_rxnorm = _load_known_codes(
        Path(rxnorm_index), "RXNORM", candidate_codes[MEDICATION], issues
    )
    for entity_type, requested, known in (
        (DIAGNOSIS, candidate_codes[DIAGNOSIS], known_icd),
        (MEDICATION, candidate_codes[MEDICATION], known_rxnorm),
    ):
        for code in sorted(requested - known):
            _issue(
                issues,
                "candidate_unknown_code",
                str(root),
                f"{entity_type} candidate {code!r} is absent from the frozen knowledge base",
            )

    references = [Path(value) for value in reference_roots]
    reference_fingerprints = _load_reference_fingerprints(references)
    normalized_documents: dict[str, str] = {
        document_id: normalize_term(read_input_text(path))
        for document_id, path in input_by_id.items()
    }
    for document_id, normalized in normalized_documents.items():
        if normalized and normalized in reference_fingerprints["documents"]:
            _issue(
                issues,
                "split_duplicate_document",
                f"input/{document_id}.txt",
                "document duplicates a train/dev document after normalization",
            )

    template_overlaps = sorted(
        {
            str(record.get("template_family"))
            for record in annotation_records.values()
            if isinstance(record.get("template_family"), str)
        }.intersection(reference_fingerprints["template_families"])
    )
    for value in template_overlaps:
        _issue(
            issues,
            "split_template_overlap",
            "annotation_log",
            f"template_family {value!r} is already present in train/dev",
        )
    if concept_partition in reference_fingerprints["concept_partitions"]:
        _issue(
            issues,
            "split_concept_partition_overlap",
            str(metadata_path),
            f"concept_partition {concept_partition!r} is already present in train/dev",
        )

    candidate_overlaps = sorted(
        holdout_candidate_concepts.intersection(
            reference_fingerprints["candidate_concepts"]
        )
    )
    for entity_type, code in candidate_overlaps:
        _issue(
            issues,
            "split_candidate_concept_overlap",
            str(root),
            f"{entity_type} code {code!r} is already present in train/dev",
        )
    mention_overlaps = sorted(
        holdout_mentions.intersection(reference_fingerprints["mentions"])
    )
    for entity_type, mention in mention_overlaps:
        _issue(
            issues,
            "split_mention_overlap",
            str(root),
            f"{entity_type} mention {mention!r} is already present in train/dev",
            severity=WARNING,
        )

    error_count = sum(issue.severity == ERROR for issue in issues)
    warning_count = sum(issue.severity == WARNING for issue in issues)
    candidate_labels_complete = (
        entity_count > 0
        and missing_candidate_count == 0
        and not any(issue.code == "candidate_unknown_code" for issue in issues)
    )
    report: dict[str, Any] = {
        "report_version": 1,
        "dataset_role": metadata.get("dataset_role"),
        "dataset_version": metadata.get("dataset_version"),
        "holdout_root": str(root).replace("\\", "/"),
        "summary": {
            "document_count": len(input_paths),
            "label_file_count": len(labels_by_id),
            "provenance_record_count": len(annotation_records),
            "entity_count": entity_count,
            "candidate_labels_complete": candidate_labels_complete,
            "error_count": error_count,
            "warning_count": warning_count,
        },
        "split_overlap_summary": {
            "template_family_count": len(template_overlaps),
            "candidate_concept_count": len(candidate_overlaps),
            "mention_count": len(mention_overlaps),
        },
        "ready_to_freeze": error_count == 0,
        "issues": [issue.to_dict() for issue in issues],
    }
    return report


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_entry(path: Path, *, base: Path, scope: str) -> dict[str, Any]:
    return {
        "scope": scope,
        "path": path.relative_to(base).as_posix(),
        "size": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def default_pipeline_files(project_root: str | Path) -> list[Path]:
    root = Path(project_root)
    paths = sorted((root / "src" / "clinical_concepts").rglob("*.py"))
    for relative in (
        "pyproject.toml",
        "scripts/run_inference.py",
        "scripts/validate_output.py",
        "data/knowledge_base/icd10/build_manifest.json",
        "data/knowledge_base/icd10/index.sqlite3",
        "data/knowledge_base/rxnorm/build_manifest.json",
        "data/knowledge_base/rxnorm/index.sqlite3",
    ):
        path = root / relative
        if path.is_file():
            paths.append(path)
    config_root = root / "configs"
    if config_root.is_dir():
        paths.extend(path for path in config_root.rglob("*") if path.is_file())
    return sorted(set(paths))


def freeze_manual_holdout(
    holdout_root: str | Path,
    *,
    reference_roots: Sequence[str | Path],
    icd_index: str | Path,
    rxnorm_index: str | Path,
    frozen_pipeline_version: str,
    project_root: str | Path,
    validation_report_path: str | Path,
    pipeline_files: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Seal a validated holdout and bind it to dataset/pipeline checksums."""

    root = Path(holdout_root)
    manifest_path = root / "freeze_manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"holdout is already frozen: {manifest_path}")
    metadata_path = root / "dataset_metadata.json"
    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError("dataset metadata must be one JSON object")
    if metadata.get("sealed") is not False:
        raise ValueError("holdout metadata is already sealed")
    if not frozen_pipeline_version.strip():
        raise ValueError("frozen_pipeline_version is required")

    report = validate_manual_holdout(
        root,
        reference_roots=reference_roots,
        icd_index=icd_index,
        rxnorm_index=rxnorm_index,
    )
    project = Path(project_root).resolve()
    report_file = Path(validation_report_path).resolve()
    try:
        report_relative = report_file.relative_to(project).as_posix()
    except ValueError as exc:
        raise ValueError("validation report must be inside project_root") from exc
    write_json(report_file, report)
    if not report["ready_to_freeze"]:
        raise ValueError(
            f"holdout failed {report['summary']['error_count']} validation gates; "
            f"see {validation_report_path}"
        )

    holdout_files = [
        *iter_input_files(root / "input"),
        *sorted((root / "labels").glob("*.json")),
        root / "annotation_log.jsonl",
    ]
    selected_pipeline_files = [
        Path(value).resolve()
        for value in (
            pipeline_files if pipeline_files is not None else default_pipeline_files(project)
        )
    ]
    if not selected_pipeline_files:
        raise ValueError("no pipeline files selected for freezing")
    for path in selected_pipeline_files:
        if not path.is_file():
            raise FileNotFoundError(f"pipeline artifact not found: {path}")
        try:
            path.relative_to(project)
        except ValueError as exc:
            raise ValueError(f"pipeline artifact is outside project root: {path}") from exc

    frozen_at = datetime.now(timezone.utc).isoformat()
    manifest: dict[str, Any] = {
        "manifest_version": 1,
        "dataset_role": "manual_holdout",
        "dataset_version": metadata.get("dataset_version"),
        "frozen_at": frozen_at,
        "frozen_pipeline_version": frozen_pipeline_version,
        "validation_report": {
            "scope": "project",
            "path": report_relative,
            "sha256": sha256_file(report_file),
            "document_count": report["summary"]["document_count"],
            "entity_count": report["summary"]["entity_count"],
            "warning_count": report["summary"]["warning_count"],
        },
        "holdout_files": [
            _file_entry(path.resolve(), base=root.resolve(), scope="holdout")
            for path in sorted(holdout_files)
        ],
        "pipeline_files": [
            _file_entry(path, base=project, scope="project")
            for path in selected_pipeline_files
        ],
        "evaluation_policy": {
            "maximum_runs": 1,
            "status": "not_run",
            "forbidden_uses": [
                "rule_writing",
                "threshold_tuning",
                "checkpoint_selection",
                "repeated_error_analysis",
            ],
        },
    }
    write_json(manifest_path, manifest)
    manifest_hash = sha256_file(manifest_path)

    metadata.update(
        {
            "status": "frozen",
            "sealed": True,
            "document_count": report["summary"]["document_count"],
            "entity_count": report["summary"]["entity_count"],
            "candidate_labels_complete": report["summary"]["candidate_labels_complete"],
            "frozen_pipeline_version": frozen_pipeline_version,
            "frozen_at": frozen_at,
            "freeze_manifest": "freeze_manifest.json",
            "freeze_manifest_sha256": manifest_hash,
            "evaluation_status": "not_run",
            "evaluation_run_count": 0,
            "first_evaluation_at": None,
        }
    )
    write_json(metadata_path, metadata)
    return {
        "sealed": True,
        "manifest_path": str(manifest_path).replace("\\", "/"),
        "manifest_sha256": manifest_hash,
        "document_count": report["summary"]["document_count"],
        "entity_count": report["summary"]["entity_count"],
        "pipeline_file_count": len(selected_pipeline_files),
    }


def verify_frozen_holdout(
    holdout_root: str | Path,
    *,
    project_root: str | Path,
) -> dict[str, Any]:
    """Recompute every tracked checksum without changing the frozen holdout."""

    root = Path(holdout_root).resolve()
    project = Path(project_root).resolve()
    metadata_path = root / "dataset_metadata.json"
    manifest_path = root / "freeze_manifest.json"
    issues: list[str] = []
    if not metadata_path.is_file() or not manifest_path.is_file():
        return {"valid": False, "issues": ["metadata or freeze manifest is missing"]}
    metadata = read_json(metadata_path)
    manifest = read_json(manifest_path)
    if not isinstance(metadata, dict) or not isinstance(manifest, dict):
        return {"valid": False, "issues": ["metadata or freeze manifest is invalid"]}
    if metadata.get("sealed") is not True or metadata.get("status") != "frozen":
        issues.append("metadata is not marked frozen and sealed")
    manifest_hash = sha256_file(manifest_path)
    if metadata.get("freeze_manifest_sha256") != manifest_hash:
        issues.append("freeze manifest checksum differs from metadata")

    validation_report = manifest.get("validation_report", {})
    if isinstance(validation_report, dict):
        report_path = project / str(validation_report.get("path", ""))
        if not report_path.is_file():
            issues.append(f"validation report is missing: {report_path}")
        elif sha256_file(report_path) != validation_report.get("sha256"):
            issues.append(f"validation report checksum changed: {report_path}")
    else:
        issues.append("manifest validation_report entry is invalid")

    for entry in [*manifest.get("holdout_files", []), *manifest.get("pipeline_files", [])]:
        if not isinstance(entry, dict):
            issues.append("manifest contains a non-object file entry")
            continue
        base = root if entry.get("scope") == "holdout" else project
        path = base / str(entry.get("path", ""))
        if not path.is_file():
            issues.append(f"tracked file is missing: {path}")
            continue
        if path.stat().st_size != entry.get("size"):
            issues.append(f"tracked file size changed: {path}")
            continue
        if sha256_file(path) != entry.get("sha256"):
            issues.append(f"tracked file checksum changed: {path}")

    return {
        "valid": not issues,
        "manifest_path": str(manifest_path).replace("\\", "/"),
        "checked_holdout_files": len(manifest.get("holdout_files", [])),
        "checked_pipeline_files": len(manifest.get("pipeline_files", [])),
        "issues": issues,
    }
