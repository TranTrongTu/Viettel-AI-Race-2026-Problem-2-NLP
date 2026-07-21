"""Combine leakage-checked synthetic transformer NER feature artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.ner.training import load_features


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def combine_features(
    input_paths: list[str | Path],
    output_path: str | Path,
    *,
    report_path: str | Path,
    force: bool = False,
) -> dict[str, Any]:
    if len(input_paths) < 2:
        raise ValueError("at least two synthetic feature artifacts are required")
    target = Path(output_path)
    if target.exists() and not force:
        raise FileExistsError(f"refusing to replace {target}; pass force=True")

    combined: list[dict[str, Any]] = []
    source_entries: list[dict[str, Any]] = []
    role_counts: Counter[str] = Counter()
    for source_index, raw_path in enumerate(input_paths, 1):
        source = Path(raw_path)
        features = load_features(
            source,
            allowed_dataset_roles=frozenset({"synthetic_train"}),
        )
        prefix = f"s{source_index}_"
        for feature in features:
            item = dict(feature)
            item["document_id"] = prefix + str(feature["document_id"])
            combined.append(item)
            role_counts[str(item["dataset_role"])] += 1
        source_entries.append(
            {
                "path": str(source).replace("\\", "/"),
                "sha256": _sha256(source),
                "feature_count": len(features),
                "document_id_prefix": prefix,
            }
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(feature, ensure_ascii=False, separators=(",", ":")) + "\n"
            for feature in combined
        ),
        encoding="utf-8",
    )
    report = {
        "artifact_version": 1,
        "purpose": "phase3_mixed_synthetic_train_features",
        "output_path": str(target).replace("\\", "/"),
        "output_sha256": _sha256(target),
        "feature_count": len(combined),
        "dataset_role_counts": dict(sorted(role_counts.items())),
        "sources": source_entries,
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", required=True, dest="input_paths")
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        report = combine_features(
            args.input_paths,
            args.output_path,
            report_path=args.report_path,
            force=args.force,
        )
    except Exception as exc:
        print(f"Feature combination failed: {exc}", file=sys.stderr)
        return 1
    print(f"feature_count={report['feature_count']}")
    print(f"dataset_role_counts={report['dataset_role_counts']}")
    print(f"output_path={report['output_path']}")
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
