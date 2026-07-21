"""Export character-span labels as validated BIO/BILOU JSONL records."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.ner import (
    align_entities_to_tags,
    build_sliding_windows,
    tokenize_with_offsets,
    validate_entity_window_coverage,
    validate_tag_round_trip,
    validate_token_window_coverage,
)
from clinical_concepts.ner.alignment import TokenizedText
from clinical_concepts.validator import validate_output_entities


ALLOWED_DATASET_ROLES = frozenset(
    {
        "synthetic_train",
        "independent_dev",
        "manual_holdout",
        "official_train",
        "official_dev",
    }
)
PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "final_holdout",
    }
)


def _read_entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{path} must contain a list of entity objects")
    return value


def _trim_entity_boundary_whitespace(
    entities: list[dict[str, Any]],
    text: str,
) -> tuple[list[dict[str, Any]], int]:
    """Make token-training spans representable without modifying source labels."""

    result: list[dict[str, Any]] = []
    changed = 0
    for index, entity in enumerate(entities):
        position = entity.get("position")
        if not isinstance(position, list) or len(position) != 2:
            raise ValueError(f"entity {index} has invalid position")
        start, end = int(position[0]), int(position[1])
        trimmed_start = start
        trimmed_end = end
        while trimmed_start < trimmed_end and text[trimmed_start].isspace():
            trimmed_start += 1
        while trimmed_end > trimmed_start and text[trimmed_end - 1].isspace():
            trimmed_end -= 1
        if trimmed_start == trimmed_end:
            raise ValueError(f"entity {index} contains only boundary whitespace")
        copied = dict(entity)
        if (trimmed_start, trimmed_end) != (start, end):
            copied["position"] = [trimmed_start, trimmed_end]
            copied["text"] = text[trimmed_start:trimmed_end]
            changed += 1
        result.append(copied)
    return result, changed


def _deduplicate_exact_entities(
    entities: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str, str]] = set()
    for entity in entities:
        start, end = entity["position"]
        key = (int(start), int(end), str(entity["type"]), str(entity["text"]))
        if key in seen:
            continue
        seen.add(key)
        result.append(entity)
    return result, len(entities) - len(result)


def _split_tokens_at_entity_boundaries(
    tokenized: TokenizedText,
    entities: list[dict[str, Any]],
) -> tuple[TokenizedText, int]:
    boundaries = {
        int(boundary)
        for entity in entities
        for boundary in entity["position"]
    }
    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    split_count = 0
    for token, (start, end) in zip(tokenized.tokens, tokenized.offsets):
        internal = sorted(boundary for boundary in boundaries if start < boundary < end)
        if not internal:
            tokens.append(token)
            offsets.append((start, end))
            continue
        split_count += len(internal)
        points = [start, *internal, end]
        for piece_start, piece_end in zip(points, points[1:]):
            tokens.append(token[piece_start - start : piece_end - start])
            offsets.append((piece_start, piece_end))
    return TokenizedText(tokens=tuple(tokens), offsets=tuple(offsets)), split_count


def _validate_source_boundary(path: Path) -> None:
    protected = PROTECTED_PATH_PARTS.intersection(part.lower() for part in path.parts)
    if protected:
        raise ValueError(
            f"refusing to export protected public/shadow data from {path}: {sorted(protected)}"
        )


def _load_metadata(path: Path, dataset_role: str) -> dict[str, Any]:
    metadata = read_json(path)
    if not isinstance(metadata, dict):
        raise ValueError(f"{path} must contain one JSON object")
    actual_role = metadata.get("dataset_role")
    if actual_role != dataset_role:
        raise ValueError(
            f"dataset role mismatch: CLI requested {dataset_role!r}, metadata has {actual_role!r}"
        )
    return metadata


def export_ner_dataset(
    input_dir: str | Path,
    labels_dir: str | Path,
    output_path: str | Path,
    *,
    dataset_role: str,
    metadata_path: str | Path | None = None,
    report_path: str | Path | None = None,
    scheme: str = "BILOU",
    max_tokens: int = 256,
    overlap_tokens: int = 64,
    trim_boundary_whitespace: bool = False,
    deduplicate_exact_entities: bool = False,
    split_tokens_on_entity_boundaries: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Build a deterministic, fully validated NER training artifact."""

    if dataset_role not in ALLOWED_DATASET_ROLES:
        raise ValueError(
            f"dataset_role must be one of {sorted(ALLOWED_DATASET_ROLES)}"
        )

    input_root = Path(input_dir)
    labels_root = Path(labels_dir)
    target = Path(output_path)
    _validate_source_boundary(input_root)
    _validate_source_boundary(labels_root)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to replace {target}; pass force=True")

    metadata_file = (
        Path(metadata_path) if metadata_path is not None else input_root.parent / "dataset_metadata.json"
    )
    metadata = _load_metadata(metadata_file, dataset_role)

    input_paths = iter_input_files(input_root)
    if not input_paths:
        raise ValueError(f"no .txt files found in {input_root}")
    input_stems = {path.stem for path in input_paths}
    label_paths = {path.stem: path for path in labels_root.glob("*.json")}
    missing_labels = sorted(input_stems - set(label_paths))
    extra_labels = sorted(set(label_paths) - input_stems)
    if missing_labels or extra_labels:
        raise ValueError(
            f"input/label mismatch; missing labels={missing_labels}, extra labels={extra_labels}"
        )

    records: list[dict[str, Any]] = []
    entity_type_counts: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    total_tokens = 0
    total_entities = 0
    boundary_whitespace_trim_count = 0
    duplicate_entity_remove_count = 0
    entity_boundary_token_split_count = 0
    max_document_tokens = 0

    for input_path in input_paths:
        text = read_input_text(input_path)
        entities = _read_entities(label_paths[input_path.stem])
        validation_issues = validate_output_entities(entities, text)
        if validation_issues:
            messages = "; ".join(issue.message for issue in validation_issues[:5])
            raise ValueError(f"{label_paths[input_path.stem]} is invalid: {messages}")
        if trim_boundary_whitespace:
            entities, changed = _trim_entity_boundary_whitespace(entities, text)
            boundary_whitespace_trim_count += changed
        if deduplicate_exact_entities:
            entities, removed = _deduplicate_exact_entities(entities)
            duplicate_entity_remove_count += removed

        try:
            tokenized = tokenize_with_offsets(text)
            if split_tokens_on_entity_boundaries:
                tokenized, split_count = _split_tokens_at_entity_boundaries(
                    tokenized, entities
                )
                entity_boundary_token_split_count += split_count
            tags = align_entities_to_tags(
                text,
                entities,
                tokenized.offsets,
                scheme=scheme,
            )
            validate_tag_round_trip(
                text,
                entities,
                tokenized.offsets,
                tags,
                scheme=scheme,
            )
            windows = build_sliding_windows(
                tokenized.offsets,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
            validate_token_window_coverage(len(tokenized.tokens), windows)
            validate_entity_window_coverage(entities, windows)
        except Exception as exc:
            raise ValueError(f"{input_path.name}: NER alignment failed: {exc}") from exc

        for entity in entities:
            entity_type_counts[str(entity["type"])] += 1
        tag_counts.update(tag for tag in tags if tag is not None)
        total_tokens += len(tokenized.tokens)
        total_entities += len(entities)
        max_document_tokens = max(max_document_tokens, len(tokenized.tokens))

        records.append(
            {
                "document_id": input_path.stem,
                "dataset_role": dataset_role,
                "text": text,
                "tokens": list(tokenized.tokens),
                "offset_mapping": [list(offset) for offset in tokenized.offsets],
                "tagging_scheme": scheme.upper(),
                "tags": tags,
                "entities": entities,
                "windows": [window.to_dict() for window in windows],
            }
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    serialized = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in records
    )
    target.write_text(serialized, encoding="utf-8")

    report: dict[str, Any] = {
        "artifact_version": 1,
        "dataset_role": dataset_role,
        "source_provenance": metadata.get("source_provenance"),
        "tagging_scheme": scheme.upper(),
        "document_count": len(records),
        "entity_count": total_entities,
        "token_count": total_tokens,
        "max_document_tokens": max_document_tokens,
        "max_tokens_per_window": max_tokens,
        "overlap_tokens": overlap_tokens,
        "entity_type_counts": dict(sorted(entity_type_counts.items())),
        "tag_counts": dict(sorted(tag_counts.items())),
        "offset_round_trip_valid": True,
        "all_entities_fit_a_window": True,
        "boundary_whitespace_trim_enabled": trim_boundary_whitespace,
        "boundary_whitespace_trim_count": boundary_whitespace_trim_count,
        "exact_entity_deduplication_enabled": deduplicate_exact_entities,
        "duplicate_entity_remove_count": duplicate_entity_remove_count,
        "entity_boundary_token_split_enabled": split_tokens_on_entity_boundaries,
        "entity_boundary_token_split_count": entity_boundary_token_split_count,
        "source_metadata": str(metadata_file).replace("\\", "/"),
        "output_path": str(target).replace("\\", "/"),
    }
    if report_path is not None:
        write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--dataset-role", required=True, choices=sorted(ALLOWED_DATASET_ROLES))
    parser.add_argument("--metadata-path")
    parser.add_argument("--report-path")
    parser.add_argument("--scheme", default="BILOU", choices=("BIO", "BILOU"))
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--overlap-tokens", type=int, default=64)
    parser.add_argument(
        "--trim-boundary-whitespace",
        action="store_true",
        help="Trim un-tokenizable leading/trailing whitespace in training spans only",
    )
    parser.add_argument(
        "--deduplicate-exact-entities",
        action="store_true",
        help="Remove repeated identical span/type labels in the training artifact only",
    )
    parser.add_argument(
        "--split-tokens-on-entity-boundaries",
        action="store_true",
        help="Split audit tokens when an official annotation ends inside a noisy token",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        report = export_ner_dataset(
            args.input_dir,
            args.labels_dir,
            args.output_path,
            dataset_role=args.dataset_role,
            metadata_path=args.metadata_path,
            report_path=args.report_path,
            scheme=args.scheme,
            max_tokens=args.max_tokens,
            overlap_tokens=args.overlap_tokens,
            trim_boundary_whitespace=args.trim_boundary_whitespace,
            deduplicate_exact_entities=args.deduplicate_exact_entities,
            split_tokens_on_entity_boundaries=args.split_tokens_on_entity_boundaries,
            force=args.force,
        )
    except Exception as exc:
        print(f"NER export failed: {exc}", file=sys.stderr)
        return 1

    for key, value in report.items():
        printable = json.dumps(value, ensure_ascii=True, sort_keys=True)
        print(f"{key}={printable}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
