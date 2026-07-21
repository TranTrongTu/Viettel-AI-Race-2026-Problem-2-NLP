"""Validate Phase 5 pair invariants, checksum, and independent-dev exclusions."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.candidate_annotations import load_candidate_annotation_set
from clinical_concepts.io import read_json
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.reranking.baseline import load_pair_rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_phase5_pairs(
    pairs_path: str | Path,
    report_path: str | Path,
    annotations_path: str | Path,
) -> dict[str, Any]:
    pairs_source = Path(pairs_path)
    rows = load_pair_rows(pairs_source)
    report = read_json(report_path)
    if not isinstance(report, dict) or report.get("artifact_version") != 1:
        raise ValueError("unsupported Phase 5 dataset report")
    digest = _sha256(pairs_source)
    if digest != report.get("output_sha256"):
        raise ValueError("Phase 5 pair checksum does not match its report")
    annotations = load_candidate_annotation_set(annotations_path)
    excluded_codes = {
        code for annotation in annotations.annotations for code in annotation.candidates
    }
    excluded_mentions = {
        normalize_term(annotation.text) for annotation in annotations.annotations
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["candidate_code"] in excluded_codes:
            raise ValueError(f"dev code leaked into pair {row['pair_id']}")
        if normalize_term(str(row["mention"])) in excluded_mentions:
            raise ValueError(f"dev mention leaked into pair {row['pair_id']}")
        groups[str(row["group_id"])].append(row)
    maximum_negatives = int(report["hard_negatives_per_query"])
    for group_id, group in groups.items():
        positives = [row for row in group if row["label"] == 1]
        negatives = [row for row in group if row["label"] == 0]
        if len(positives) != 1:
            raise ValueError(f"group {group_id} does not have exactly one positive")
        if not 1 <= len(negatives) <= maximum_negatives:
            raise ValueError(f"group {group_id} has an invalid negative count")
        positive = positives[0]
        if positive["candidate_code"] != positive["positive_code"]:
            raise ValueError(f"group {group_id} positive code mismatch")
        if any(row["candidate_code"] == positive["positive_code"] for row in negatives):
            raise ValueError(f"group {group_id} contains a false negative")
        for field in ("split", "vocabulary", "mention", "positive_code"):
            if len({str(row[field]) for row in group}) != 1:
                raise ValueError(f"group {group_id} is inconsistent for {field}")
        if len({str(row["candidate_code"]) for row in group}) != len(group):
            raise ValueError(f"group {group_id} contains duplicate candidates")
    label_counts = Counter(str(row["label"]) for row in rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    if dict(sorted(label_counts.items())) != report.get("label_counts"):
        raise ValueError("Phase 5 label counts differ from report")
    if dict(sorted(split_counts.items())) != report.get("split_counts"):
        raise ValueError("Phase 5 split counts differ from report")
    if len(rows) != report.get("pair_count") or len(groups) != report.get("query_group_count"):
        raise ValueError("Phase 5 row/group counts differ from report")
    return {
        "valid": True,
        "pair_count": len(rows),
        "query_group_count": len(groups),
        "label_counts": dict(sorted(label_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "output_sha256": digest,
        "excluded_code_count": len(excluded_codes),
        "excluded_mention_count": len(excluded_mentions),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs",
        default="data/processed/reranker/phase5_kb_pairs_v1.jsonl",
    )
    parser.add_argument("--report", default="logs/phase5_kb_pairs_v1.json")
    parser.add_argument("--annotations", default="data/dev/candidate_annotations.json")
    args = parser.parse_args()
    try:
        result = validate_phase5_pairs(args.pairs, args.report, args.annotations)
    except Exception as exc:
        print(f"Phase 5 pair validation failed: {exc}", file=sys.stderr)
        return 1
    print(f"valid={str(result['valid']).lower()}")
    print(f"pairs={result['pair_count']}")
    print(f"query_groups={result['query_group_count']}")
    print(f"output_sha256={result['output_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
