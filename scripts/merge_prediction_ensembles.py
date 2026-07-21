"""Merge a primary prediction directory with conservative secondary additions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json
from clinical_concepts.postprocessing.ensemble import merge_supported_secondary_entities
from clinical_concepts.schema import ENTITY_TYPES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary-dir", required=True)
    parser.add_argument("--secondary-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--add-types", nargs="+", required=True, choices=sorted(ENTITY_TYPES))
    parser.add_argument(
        "--require-candidates",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--reject-same-type-overlap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()

    primary_dir = Path(args.primary_dir)
    secondary_dir = Path(args.secondary_dir)
    output_dir = Path(args.output_dir)
    primary_files = sorted(primary_dir.glob("*.json"), key=lambda path: path.name)
    secondary_names = {path.name for path in secondary_dir.glob("*.json")}
    primary_names = {path.name for path in primary_files}
    if not primary_files or primary_names != secondary_names:
        raise ValueError("primary and secondary prediction file sets must match and be non-empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    added = 0
    for primary_path in primary_files:
        primary = read_json(primary_path)
        secondary = read_json(secondary_dir / primary_path.name)
        if not isinstance(primary, list) or not isinstance(secondary, list):
            raise ValueError(f"prediction {primary_path.name} must be a JSON list")
        merged = merge_supported_secondary_entities(
            primary,
            secondary,
            add_types=args.add_types,
            require_candidates=args.require_candidates,
            reject_same_type_overlap=args.reject_same_type_overlap,
        )
        added += len(merged) - len(primary)
        write_json(output_dir / primary_path.name, merged)
    print(f"files={len(primary_files)} added_entities={added}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
