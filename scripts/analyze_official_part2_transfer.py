"""Measure leakage-safe train-to-dev transfer signals for official Part 2."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.evaluation.jaccard import jaccard_similarity
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.validator import validate_output_entities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", default="data/official_part2/train")
    parser.add_argument("--dev-root", default="data/official_part2/dev")
    parser.add_argument(
        "--report-path",
        default="logs/official_part2_train_dev_transfer_analysis.json",
    )
    return parser.parse_args()


def _load_split(root: str | Path) -> list[dict[str, Any]]:
    split_root = Path(root)
    documents: list[dict[str, Any]] = []
    for input_path in iter_input_files(split_root / "input"):
        labels_path = split_root / "labels" / f"{input_path.stem}.json"
        if not labels_path.is_file():
            raise FileNotFoundError(f"missing labels for {input_path.name}")
        text = read_input_text(input_path)
        entities = read_json(labels_path)
        if not isinstance(entities, list) or not all(isinstance(item, dict) for item in entities):
            raise ValueError(f"{labels_path} must contain a list of objects")
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"invalid labels in {labels_path}: {issues[:3]}")
        documents.append({"text": text, "entities": entities})
    if not documents:
        raise ValueError(f"no documents found under {split_root}")
    return documents


def _mention(entity: dict[str, Any]) -> str:
    return str(entity["text"]).strip()


def _assertions(entity: dict[str, Any]) -> tuple[str, ...]:
    values = entity.get("assertions", [])
    return tuple(sorted(str(value) for value in values)) if isinstance(values, list) else ()


def _candidates(entity: dict[str, Any]) -> tuple[str, ...]:
    values = entity.get("candidates", [])
    return tuple(sorted(str(value) for value in values)) if isinstance(values, list) else ()


def analyze_transfer(
    train_documents: list[dict[str, Any]],
    dev_documents: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_types: dict[str, Counter[str]] = defaultdict(Counter)
    normalized_types: dict[str, Counter[str]] = defaultdict(Counter)
    assertion_sets: dict[tuple[str, str], Counter[tuple[str, ...]]] = defaultdict(Counter)
    candidate_sets: dict[tuple[str, str], Counter[tuple[str, ...]]] = defaultdict(Counter)

    train_entity_count = 0
    for document in train_documents:
        for entity in document["entities"]:
            mention = _mention(entity)
            normalized = normalize_term(mention)
            entity_type = str(entity["type"])
            if not normalized:
                continue
            train_entity_count += 1
            raw_types[mention.casefold()][entity_type] += 1
            normalized_types[normalized][entity_type] += 1
            assertion_sets[(normalized, entity_type)][_assertions(entity)] += 1
            candidates = _candidates(entity)
            if candidates:
                candidate_sets[(normalized, entity_type)][candidates] += 1

    totals: Counter[str] = Counter()
    raw_seen: Counter[str] = Counter()
    normalized_seen: Counter[str] = Counter()
    pure_normalized_seen: Counter[str] = Counter()
    assertion_seen: Counter[str] = Counter()
    assertion_score_sum: Counter[str] = Counter()
    candidate_positive: Counter[str] = Counter()
    candidate_seen: Counter[str] = Counter()
    candidate_score_sum: Counter[str] = Counter()

    for document in dev_documents:
        for entity in document["entities"]:
            mention = _mention(entity)
            normalized = normalize_term(mention)
            entity_type = str(entity["type"])
            totals[entity_type] += 1
            if raw_types.get(mention.casefold(), Counter()).get(entity_type, 0):
                raw_seen[entity_type] += 1
            type_counts = normalized_types.get(normalized, Counter())
            if type_counts.get(entity_type, 0):
                normalized_seen[entity_type] += 1
                if len(type_counts) == 1:
                    pure_normalized_seen[entity_type] += 1

            assertion_counter = assertion_sets.get((normalized, entity_type))
            if assertion_counter:
                prediction = assertion_counter.most_common(1)[0][0]
                assertion_seen[entity_type] += 1
                assertion_score_sum[entity_type] += jaccard_similarity(
                    _assertions(entity), prediction
                )

            gold_candidates = _candidates(entity)
            if gold_candidates:
                candidate_positive[entity_type] += 1
                candidate_counter = candidate_sets.get((normalized, entity_type))
                if candidate_counter:
                    prediction = candidate_counter.most_common(1)[0][0]
                    candidate_seen[entity_type] += 1
                    candidate_score_sum[entity_type] += jaccard_similarity(
                        gold_candidates, prediction
                    )

    per_type: dict[str, Any] = {}
    for entity_type in sorted(totals):
        total = totals[entity_type]
        assertion_covered = assertion_seen[entity_type]
        candidate_covered = candidate_seen[entity_type]
        per_type[entity_type] = {
            "dev_entities": total,
            "raw_same_type_seen": raw_seen[entity_type],
            "raw_same_type_coverage": raw_seen[entity_type] / total,
            "normalized_same_type_seen": normalized_seen[entity_type],
            "normalized_same_type_coverage": normalized_seen[entity_type] / total,
            "normalized_type_pure_seen": pure_normalized_seen[entity_type],
            "normalized_type_pure_coverage": pure_normalized_seen[entity_type] / total,
            "assertion_memory_covered": assertion_covered,
            "assertion_memory_coverage": assertion_covered / total,
            "assertion_memory_jaccard_on_covered": (
                assertion_score_sum[entity_type] / assertion_covered
                if assertion_covered
                else None
            ),
            "positive_candidate_entities": candidate_positive[entity_type],
            "candidate_memory_covered": candidate_covered,
            "candidate_memory_positive_coverage": (
                candidate_covered / candidate_positive[entity_type]
                if candidate_positive[entity_type]
                else None
            ),
            "candidate_memory_jaccard_on_covered": (
                candidate_score_sum[entity_type] / candidate_covered
                if candidate_covered
                else None
            ),
        }

    total_dev = sum(totals.values())
    total_candidate_positive = sum(candidate_positive.values())
    total_candidate_covered = sum(candidate_seen.values())
    return {
        "report_version": 1,
        "report_role": "aggregate_train_to_dev_transfer_analysis",
        "contains_clinical_text": False,
        "train_document_count": len(train_documents),
        "dev_document_count": len(dev_documents),
        "train_entity_count": train_entity_count,
        "dev_entity_count": total_dev,
        "normalized_alias_count": len(normalized_types),
        "normalized_type_pure_alias_count": sum(
            1 for counts in normalized_types.values() if len(counts) == 1
        ),
        "overall": {
            "raw_same_type_coverage": sum(raw_seen.values()) / total_dev,
            "normalized_same_type_coverage": sum(normalized_seen.values()) / total_dev,
            "normalized_type_pure_coverage": sum(pure_normalized_seen.values()) / total_dev,
            "candidate_memory_positive_coverage": (
                total_candidate_covered / total_candidate_positive
                if total_candidate_positive
                else None
            ),
            "candidate_memory_jaccard_on_covered": (
                sum(candidate_score_sum.values()) / total_candidate_covered
                if total_candidate_covered
                else None
            ),
        },
        "per_type": per_type,
    }


def main() -> int:
    args = parse_args()
    report = analyze_transfer(_load_split(args.train_root), _load_split(args.dev_root))
    write_json(args.report_path, report)
    print(
        f"train={report['train_entity_count']} dev={report['dev_entity_count']} "
        f"normalized_coverage={report['overall']['normalized_same_type_coverage']:.6f} "
        f"pure_coverage={report['overall']['normalized_type_pure_coverage']:.6f}"
    )
    print(f"report={args.report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
