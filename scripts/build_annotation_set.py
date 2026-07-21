"""Build an offset-safe annotation set from a manually curated manifest."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_input_text, read_json, write_json
from clinical_concepts.validator import validate_output_entities

ALLOWED_DATASET_ROLES = frozenset(
    {"public_audit", "synthetic_train", "independent_dev", "shadow_private"}
)
PUBLIC_TEST_PROVENANCE = "organizer_public_test"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-input-dir", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _select_matches(
    input_text: str,
    spec: dict[str, Any],
    document_name: str,
) -> list[re.Match[str]]:
    phrase = spec["text"]
    flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
    matches = list(re.finditer(re.escape(phrase), input_text, flags=flags))
    expected_count = spec.get("expected_count")
    if expected_count is not None and len(matches) != expected_count:
        raise ValueError(
            f"{document_name}: {phrase!r} expected {expected_count} matches, found {len(matches)}"
        )

    occurrences = spec.get("occurrences", "all")
    if occurrences == "all":
        return matches
    if not isinstance(occurrences, list) or not all(isinstance(item, int) for item in occurrences):
        raise ValueError(f"{document_name}: occurrences must be 'all' or a list of one-based indexes")

    selected: list[re.Match[str]] = []
    for occurrence in occurrences:
        if occurrence < 1 or occurrence > len(matches):
            raise ValueError(f"{document_name}: occurrence {occurrence} is out of range for {phrase!r}")
        selected.append(matches[occurrence - 1])
    return selected


def build_document_labels(
    input_text: str,
    specs: list[dict[str, Any]],
    document_name: str,
) -> list[dict[str, Any]]:
    entities: list[dict[str, Any]] = []
    seen: set[tuple[int, int, str]] = set()

    for spec in specs:
        for match in _select_matches(input_text, spec, document_name):
            key = (match.start(), match.end(), spec["type"])
            if key in seen:
                raise ValueError(f"{document_name}: duplicate annotation at {key}")
            seen.add(key)
            entities.append(
                {
                    "text": input_text[match.start() : match.end()],
                    "type": spec["type"],
                    "candidates": list(spec.get("candidates", [])),
                    "assertions": list(spec.get("assertions", [])),
                    "position": [match.start(), match.end()],
                }
            )

    entities.sort(key=lambda entity: (entity["position"][0], entity["position"][1], entity["type"]))
    issues = validate_output_entities(entities, input_text)
    if issues:
        details = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
        raise ValueError(f"{document_name}: invalid generated labels: {details}")
    return entities


def validate_dataset_provenance(manifest: dict[str, Any]) -> tuple[str, str]:
    dataset_role = manifest.get("dataset_role")
    source_provenance = manifest.get("source_provenance")
    if dataset_role not in ALLOWED_DATASET_ROLES:
        raise ValueError(f"dataset_role must be one of {sorted(ALLOWED_DATASET_ROLES)}")
    if not isinstance(source_provenance, str) or not source_provenance.strip():
        raise ValueError("source_provenance must be a non-empty string")
    if dataset_role != "public_audit" and source_provenance == PUBLIC_TEST_PROVENANCE:
        raise ValueError("organizer public test may only be built as public_audit")
    return dataset_role, source_provenance


def build_annotation_set(
    source_input_dir: str | Path,
    manifest_path: str | Path,
    output_dir: str | Path,
) -> tuple[int, int]:
    manifest = read_json(manifest_path)
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    dataset_role, source_provenance = validate_dataset_provenance(manifest)
    documents = manifest.get("documents")
    if not isinstance(documents, dict) or not documents:
        raise ValueError("manifest.documents must be a non-empty object")

    source_root = Path(source_input_dir)
    output_root = Path(output_dir)
    input_root = output_root / "input"
    label_root = output_root / "labels"
    entity_count = 0

    for document_name, specs in documents.items():
        if not isinstance(specs, list):
            raise ValueError(f"{document_name}: annotation specs must be a list")
        source_path = source_root / document_name
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        input_text = read_input_text(source_path)
        entities = build_document_labels(input_text, specs, document_name)

        input_root.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, input_root / document_name)
        write_json(label_root / f"{Path(document_name).stem}.json", entities)
        entity_count += len(entities)

    write_json(
        output_root / "dataset_metadata.json",
        {
            "dataset_role": dataset_role,
            "source_provenance": source_provenance,
            "document_count": len(documents),
            "entity_count": entity_count,
        },
    )
    return len(documents), entity_count


def main() -> int:
    args = parse_args()
    try:
        document_count, entity_count = build_annotation_set(
            args.source_input_dir,
            args.manifest,
            args.output_dir,
        )
    except Exception as exc:
        print(f"Annotation set build failed: {exc}", file=sys.stderr)
        return 1

    print(f"Built {document_count} documents with {entity_count} labeled entities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
