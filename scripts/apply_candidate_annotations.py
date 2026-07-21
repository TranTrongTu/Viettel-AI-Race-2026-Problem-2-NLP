"""Apply adjudicated ICD-10/RxNorm annotations to independent dev labels."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.candidate_annotations import (
    ADJUDICATED,
    load_candidate_annotation_set,
)
from clinical_concepts.io import read_json, write_json
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES


def _read_entities(path: Path) -> list[dict[str, Any]]:
    value = read_json(path)
    if not isinstance(value, list) or not all(isinstance(entity, dict) for entity in value):
        raise ValueError(f"{path} must contain a list of objects")
    return value


def apply_annotations(
    labels_dir: str | Path,
    annotations_path: str | Path,
    metadata_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, int | bool | str]:
    annotation_set = load_candidate_annotation_set(annotations_path)
    annotations = annotation_set.by_key()
    label_paths = sorted(Path(labels_dir).glob("*.json"))
    if not label_paths:
        raise ValueError(f"no label files found in {labels_dir}")

    records: list[tuple[Path, list[dict[str, Any]]]] = []
    occurrences: Counter[tuple[str, str]] = Counter()
    for path in label_paths:
        entities = _read_entities(path)
        records.append((path, entities))
        for entity in entities:
            entity_type = str(entity.get("type", ""))
            if entity_type in CANDIDATE_ENTITY_TYPES:
                occurrences[(entity_type, str(entity.get("text", "")))] += 1

    missing = sorted(set(occurrences) - set(annotations))
    extra = sorted(set(annotations) - set(occurrences))
    if missing:
        raise ValueError(f"candidate mentions without annotations: {missing}")
    if extra:
        raise ValueError(f"annotations not present in labels: {extra}")

    changed_files = 0
    adjudicated_occurrences = 0
    unresolved_occurrences = 0
    for path, entities in records:
        changed = False
        for entity in entities:
            key = (str(entity.get("type", "")), str(entity.get("text", "")))
            annotation = annotations.get(key)
            if annotation is None:
                continue
            desired = list(annotation.candidates) if annotation.status == ADJUDICATED else []
            if annotation.status == ADJUDICATED:
                adjudicated_occurrences += 1
            else:
                unresolved_occurrences += 1
            current = entity.get("candidates", [])
            if current not in ([], desired) and not force:
                raise ValueError(
                    f"{path}: refusing to replace existing candidates for {key}: {current}"
                )
            if current != desired:
                entity["candidates"] = desired
                changed = True
        if changed:
            write_json(path, entities)
            changed_files += 1

    metadata = read_json(metadata_path)
    if not isinstance(metadata, dict):
        raise ValueError(f"{metadata_path} must contain one JSON object")
    if metadata.get("dataset_role") != annotation_set.dataset_role:
        raise ValueError("dataset role differs between metadata and annotations")
    metadata.update(
        {
            "candidate_labels_complete": unresolved_occurrences == 0,
            "candidate_annotation_version": annotation_set.metadata.get("annotation_version"),
            "candidate_annotation_file": str(Path(annotations_path)).replace("\\", "/"),
            "candidate_unique_concepts": len(annotations),
            "candidate_adjudicated_unique_concepts": sum(
                annotation.status == ADJUDICATED for annotation in annotations.values()
            ),
            "candidate_unresolved_unique_concepts": sum(
                annotation.status != ADJUDICATED for annotation in annotations.values()
            ),
            "candidate_adjudicated_occurrences": adjudicated_occurrences,
            "candidate_unresolved_occurrences": unresolved_occurrences,
        }
    )
    write_json(metadata_path, metadata)

    return {
        "file_count": len(label_paths),
        "changed_files": changed_files,
        "unique_concepts": len(annotations),
        "adjudicated_unique_concepts": metadata["candidate_adjudicated_unique_concepts"],
        "unresolved_unique_concepts": metadata["candidate_unresolved_unique_concepts"],
        "adjudicated_occurrences": adjudicated_occurrences,
        "unresolved_occurrences": unresolved_occurrences,
        "candidate_labels_complete": metadata["candidate_labels_complete"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", default="data/dev/labels")
    parser.add_argument("--annotations", default="data/dev/candidate_annotations.json")
    parser.add_argument("--metadata", default="data/dev/dataset_metadata.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        result = apply_annotations(
            args.labels_dir,
            args.annotations,
            args.metadata,
            force=args.force,
        )
    except Exception as exc:
        print(f"Candidate annotation failed: {exc}", file=sys.stderr)
        return 1

    for key, value in result.items():
        print(f"{key}={value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
