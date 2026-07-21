"""Fast-tokenizer feature building for transformer NER training."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from clinical_concepts.ner.alignment import AlignmentError, align_entities_to_tags
from clinical_concepts.schema import DIAGNOSIS, LAB_RESULT, LAB_TEST, MEDICATION, SYMPTOM


ENTITY_TYPE_ORDER = (SYMPTOM, LAB_TEST, LAB_RESULT, DIAGNOSIS, MEDICATION)
TAG_PREFIXES = ("B", "I", "L", "U")
PROTECTED_PATH_PARTS = frozenset(
    {
        "public_audit",
        "shadow_private",
        "shadow_compromised_v1",
        "manual_holdout_review_v1",
        "final_holdout",
    }
)


@dataclass(frozen=True, slots=True)
class TransformerNerFeature:
    document_id: str
    dataset_role: str
    window_index: int
    input_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    token_type_ids: tuple[int, ...] | None
    offset_mapping: tuple[tuple[int, int], ...]
    labels: tuple[int, ...]
    owner_entity_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["input_ids"] = list(self.input_ids)
        value["attention_mask"] = list(self.attention_mask)
        value["token_type_ids"] = (
            list(self.token_type_ids) if self.token_type_ids is not None else None
        )
        value["offset_mapping"] = [list(offset) for offset in self.offset_mapping]
        value["labels"] = list(self.labels)
        value["owner_entity_indices"] = list(self.owner_entity_indices)
        return value


def build_label_maps() -> tuple[dict[str, int], dict[int, str]]:
    labels = ["O"]
    for entity_type in ENTITY_TYPE_ORDER:
        labels.extend(f"{prefix}-{entity_type}" for prefix in TAG_PREFIXES)
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}
    return label2id, id2label


def _as_windows(value: Any, field: str) -> list[list[Any]]:
    if not isinstance(value, list):
        raise AlignmentError(f"tokenizer field {field!r} must be a list")
    if not value:
        return []
    if isinstance(value[0], list):
        return value
    return [value]


def _entity_bounds(entity: dict[str, Any]) -> tuple[int, int]:
    position = entity.get("position")
    if (
        not isinstance(position, (list, tuple))
        or len(position) != 2
        or not all(isinstance(value, int) for value in position)
    ):
        raise AlignmentError("entity position must contain two integers")
    return position[0], position[1]


def expand_entities_to_token_boundaries(
    text: str,
    entities: Sequence[dict[str, Any]],
    offsets: Sequence[Sequence[int]],
) -> tuple[list[dict[str, Any]], int, int]:
    """Repair noisy official spans that begin or end inside a model token."""

    content_offsets = sorted(
        {
            (int(offset[0]), int(offset[1]))
            for offset in offsets
            if len(offset) == 2 and (int(offset[0]), int(offset[1])) != (0, 0)
        }
    )
    repaired: list[dict[str, Any]] = []
    repair_count = 0
    seen: set[tuple[int, int, str, str]] = set()
    duplicate_count = 0
    for index, entity in enumerate(entities):
        start, end = _entity_bounds(entity)
        overlapping = [
            (token_start, token_end)
            for token_start, token_end in content_offsets
            if token_start < end and start < token_end
        ]
        if not overlapping:
            raise AlignmentError(
                f"entity {index} [{start}, {end}) has no overlapping model token"
            )
        model_start = overlapping[0][0]
        model_end = overlapping[-1][1]
        copied = dict(entity)
        if (model_start, model_end) != (start, end):
            copied["position"] = [model_start, model_end]
            copied["text"] = text[model_start:model_end]
            repair_count += 1
        key = (model_start, model_end, str(copied["type"]), str(copied["text"]))
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        repaired.append(copied)
    return repaired, repair_count, duplicate_count


def _content_bounds(offsets: Sequence[tuple[int, int]]) -> tuple[int, int]:
    content = [offset for offset in offsets if offset != (0, 0)]
    if not content:
        raise AlignmentError("tokenizer produced a window without content tokens")
    return content[0][0], content[-1][1]


def _choose_entity_owners(
    entities: Sequence[dict[str, Any]],
    window_offsets: Sequence[Sequence[tuple[int, int]]],
) -> dict[int, int]:
    bounds = [_content_bounds(offsets) for offsets in window_offsets]
    owners: dict[int, int] = {}
    for entity_index, entity in enumerate(entities):
        start, end = _entity_bounds(entity)
        candidates: list[tuple[int, int, int]] = []
        for window_index, (char_start, char_end) in enumerate(bounds):
            if char_start <= start and end <= char_end:
                balanced_context = min(start - char_start, char_end - end)
                total_context = (start - char_start) + (char_end - end)
                candidates.append((balanced_context, total_context, -window_index))
        if not candidates:
            raise AlignmentError(
                f"entity {entity_index} [{start}, {end}) does not fit any tokenizer window"
            )
        best = max(candidates)
        owners[entity_index] = -best[2]
    return owners


def _mask_non_owner_entity_tokens(
    labels: list[int],
    offsets: Sequence[tuple[int, int]],
    entities: Sequence[dict[str, Any]],
    owners: dict[int, int],
    window_index: int,
) -> None:
    for entity_index, entity in enumerate(entities):
        if owners[entity_index] == window_index:
            continue
        start, end = _entity_bounds(entity)
        for token_index, (token_start, token_end) in enumerate(offsets):
            if (token_start, token_end) == (0, 0):
                continue
            if token_start < end and start < token_end:
                labels[token_index] = -100


def build_document_features(
    record: dict[str, Any],
    tokenizer: Any,
    *,
    max_length: int,
    stride: int,
    scheme: str = "BILOU",
) -> list[TransformerNerFeature]:
    """Retokenize one character-span record and assign one owner window per entity."""

    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("Phase 3 requires a fast tokenizer with offset mapping")
    if max_length < 8:
        raise ValueError("max_length must be at least 8")
    if not 0 <= stride < max_length - 2:
        raise ValueError("stride must satisfy 0 <= stride < max_length - 2")

    text = record.get("text")
    document_id = record.get("document_id")
    dataset_role = record.get("dataset_role")
    entities = record.get("entities")
    if not isinstance(text, str) or not isinstance(document_id, str):
        raise ValueError("record requires string text and document_id")
    if not isinstance(dataset_role, str) or not dataset_role:
        raise ValueError("record requires a non-empty dataset_role")
    if not isinstance(entities, list) or not all(isinstance(item, dict) for item in entities):
        raise ValueError("record entities must be a list of objects")

    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        padding=False,
    )
    input_windows = _as_windows(encoded.get("input_ids"), "input_ids")
    attention_windows = _as_windows(encoded.get("attention_mask"), "attention_mask")
    offset_windows_raw = _as_windows(encoded.get("offset_mapping"), "offset_mapping")
    special_windows = _as_windows(
        encoded.get("special_tokens_mask"), "special_tokens_mask"
    )
    token_type_value = encoded.get("token_type_ids")
    token_type_windows = (
        _as_windows(token_type_value, "token_type_ids")
        if token_type_value is not None
        else None
    )
    window_count = len(input_windows)
    if not window_count or not (
        len(attention_windows) == len(offset_windows_raw) == len(special_windows) == window_count
    ):
        raise AlignmentError("tokenizer returned inconsistent overflow windows")
    if token_type_windows is not None and len(token_type_windows) != window_count:
        raise AlignmentError("token_type_ids window count differs")

    offset_windows: list[tuple[tuple[int, int], ...]] = []
    for window_index, (input_ids, offsets, special_mask) in enumerate(
        zip(input_windows, offset_windows_raw, special_windows)
    ):
        if not len(input_ids) == len(offsets) == len(special_mask):
            raise AlignmentError(f"tokenizer window {window_index} has inconsistent lengths")
        normalized_offsets: list[tuple[int, int]] = []
        for token_index, (raw_offset, is_special) in enumerate(zip(offsets, special_mask)):
            if not isinstance(raw_offset, (list, tuple)) or len(raw_offset) != 2:
                raise AlignmentError(
                    f"window {window_index} token {token_index} has invalid offset"
                )
            offset = (int(raw_offset[0]), int(raw_offset[1]))
            if int(is_special):
                offset = (0, 0)
            normalized_offsets.append(offset)
        offset_windows.append(tuple(normalized_offsets))

    owners = _choose_entity_owners(entities, offset_windows)
    label2id, _ = build_label_maps()
    features: list[TransformerNerFeature] = []
    for window_index in range(window_count):
        offsets = offset_windows[window_index]
        owner_indices = tuple(
            entity_index
            for entity_index in range(len(entities))
            if owners[entity_index] == window_index
        )
        owned_entities = [entities[index] for index in owner_indices]
        tags = align_entities_to_tags(text, owned_entities, offsets, scheme=scheme)
        labels = [-100 if tag is None else label2id[tag] for tag in tags]
        _mask_non_owner_entity_tokens(
            labels,
            offsets,
            entities,
            owners,
            window_index,
        )
        features.append(
            TransformerNerFeature(
                document_id=document_id,
                dataset_role=dataset_role,
                window_index=window_index,
                input_ids=tuple(int(value) for value in input_windows[window_index]),
                attention_mask=tuple(
                    int(value) for value in attention_windows[window_index]
                ),
                token_type_ids=(
                    tuple(int(value) for value in token_type_windows[window_index])
                    if token_type_windows is not None
                    else None
                ),
                offset_mapping=offsets,
                labels=tuple(labels),
                owner_entity_indices=owner_indices,
            )
        )
    return features


def read_ner_records(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    protected = PROTECTED_PATH_PARTS.intersection(part.casefold() for part in source.parts)
    if protected:
        raise ValueError(f"refusing protected holdout/public/shadow artifact: {sorted(protected)}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{source}:{line_number} must be an object")
        records.append(value)
    if not records:
        raise ValueError(f"no records found in {source}")
    return records


def export_transformer_features(
    source_path: str | Path,
    output_path: str | Path,
    tokenizer: Any,
    *,
    max_length: int,
    stride: int,
    expand_entity_boundaries: bool = False,
    report_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    target = Path(output_path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to replace {target}; pass force=True")
    records = read_ner_records(source_path)
    features: list[TransformerNerFeature] = []
    source_entity_count = 0
    entity_count = 0
    token_boundary_repair_count = 0
    token_boundary_duplicate_remove_count = 0
    role_counts: Counter[str] = Counter()
    for record in records:
        role_counts[str(record.get("dataset_role", ""))] += 1
        entities = record.get("entities", [])
        source_entity_count += len(entities) if isinstance(entities, list) else 0
        prepared_record = record
        if expand_entity_boundaries:
            encoded_full = tokenizer(
                str(record.get("text", "")),
                add_special_tokens=False,
                truncation=False,
                return_offsets_mapping=True,
            )
            raw_offsets = encoded_full.get("offset_mapping")
            if not isinstance(raw_offsets, list):
                raise AlignmentError("tokenizer did not return full-document offsets")
            if raw_offsets and isinstance(raw_offsets[0], list) and raw_offsets[0] and isinstance(raw_offsets[0][0], (list, tuple)):
                raw_offsets = raw_offsets[0]
            repaired, repair_count, duplicate_count = expand_entities_to_token_boundaries(
                str(record.get("text", "")),
                entities,
                raw_offsets,
            )
            prepared_record = dict(record)
            prepared_record["entities"] = repaired
            entities = repaired
            token_boundary_repair_count += repair_count
            token_boundary_duplicate_remove_count += duplicate_count
        entity_count += len(entities) if isinstance(entities, list) else 0
        try:
            features.extend(
                build_document_features(
                    prepared_record,
                    tokenizer,
                    max_length=max_length,
                    stride=stride,
                )
            )
        except Exception as exc:
            document_id = record.get("document_id", "unknown")
            raise AlignmentError(
                f"document {document_id}: transformer alignment failed: {exc}"
            ) from exc

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(feature.to_dict(), ensure_ascii=False, separators=(",", ":"))
            + "\n"
            for feature in features
        ),
        encoding="utf-8",
    )
    label2id, id2label = build_label_maps()
    report = {
        "artifact_version": 1,
        "source_path": str(source_path).replace("\\", "/"),
        "output_path": str(target).replace("\\", "/"),
        "tokenizer_name_or_path": str(getattr(tokenizer, "name_or_path", "unknown")),
        "tokenizer_class": tokenizer.__class__.__name__,
        "tokenizer_is_fast": bool(getattr(tokenizer, "is_fast", False)),
        "document_count": len(records),
        "window_count": len(features),
        "source_entity_count": source_entity_count,
        "entity_count": entity_count,
        "owner_assignment_count": sum(
            len(feature.owner_entity_indices) for feature in features
        ),
        "dataset_role_counts": dict(sorted(role_counts.items())),
        "max_length": max_length,
        "stride": stride,
        "token_boundary_expansion_enabled": expand_entity_boundaries,
        "token_boundary_repair_count": token_boundary_repair_count,
        "token_boundary_duplicate_remove_count": token_boundary_duplicate_remove_count,
        "scheme": "BILOU",
        "label2id": label2id,
        "id2label": {str(key): value for key, value in id2label.items()},
        "all_entities_have_one_owner_window": (
            entity_count
            == sum(len(feature.owner_entity_indices) for feature in features)
        ),
    }
    if not report["all_entities_have_one_owner_window"]:
        raise AlignmentError("entity owner assignment count differs from source labels")
    if report_path is not None:
        from clinical_concepts.io import write_json

        write_json(report_path, report)
    return report


def iter_feature_dicts(path: str | Path) -> Iterable[dict[str, Any]]:
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} must be an object")
        yield value
