"""Create a candidate coverage report for independent train/dev predictions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ALLOWED_ROLES = {"synthetic_train", "independent_dev"}
CANDIDATE_TYPES = {"CHẨN_ĐOÁN", "THUỐC"}


def build_report(prediction_dir: Path, dataset_role: str) -> dict[str, Any]:
    if dataset_role not in ALLOWED_ROLES:
        raise ValueError(
            "candidate error details are allowed only for synthetic_train or independent_dev; "
            "never use this script on public test or sealed shadow data"
        )
    paths = sorted(prediction_dir.glob("*.json"))
    counts: Counter[tuple[str, str]] = Counter()
    unmapped: dict[str, set[str]] = {entity_type: set() for entity_type in CANDIDATE_TYPES}
    candidate_codes: set[str] = set()
    entity_count = 0

    for path in paths:
        entities = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entities, list):
            raise ValueError(f"{path}: prediction must be a JSON list")
        for entity in entities:
            entity_count += 1
            entity_type = str(entity.get("type", ""))
            candidates = entity.get("candidates", [])
            mapped = bool(candidates)
            counts[(entity_type, "total")] += 1
            counts[(entity_type, "mapped" if mapped else "unmapped")] += 1
            if entity_type in CANDIDATE_TYPES and not mapped:
                unmapped[entity_type].add(str(entity.get("text", "")))
            if isinstance(candidates, list):
                candidate_codes.update(str(code) for code in candidates)

    entity_types = sorted({entity_type for entity_type, _ in counts})
    return {
        "dataset_role": dataset_role,
        "prediction_dir": str(prediction_dir).replace("\\", "/"),
        "file_count": len(paths),
        "entity_count": entity_count,
        "coverage_is_not_accuracy": True,
        "coverage": {
            entity_type: {
                "mapped": counts[(entity_type, "mapped")],
                "unmapped": counts[(entity_type, "unmapped")],
                "total": counts[(entity_type, "total")],
            }
            for entity_type in entity_types
        },
        "unmapped_candidate_mentions": {
            entity_type: sorted(values) for entity_type, values in sorted(unmapped.items())
        },
        "unique_candidate_code_count": len(candidate_codes),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--dataset-role", required=True, choices=sorted(ALLOWED_ROLES))
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    report_path = Path(args.report_path)
    if report_path.exists() and not args.force:
        parser.error(f"report already exists: {report_path}; pass --force to replace it")
    report = build_report(Path(args.prediction_dir), args.dataset_role)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
