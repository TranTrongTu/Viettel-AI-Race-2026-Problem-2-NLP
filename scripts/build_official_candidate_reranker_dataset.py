"""Build official-train candidate pairs with concept-disjoint internal validation."""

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

from clinical_concepts.io import read_json, write_json
from clinical_concepts.knowledge_base.retrieval import KnowledgeBaseIndex
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import DIAGNOSIS, MEDICATION


def _concept_split(vocabulary: str, code: str, *, seed: int, validation_percent: int) -> str:
    digest = hashlib.sha256(f"{seed}:{vocabulary}:{code}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "official_train_internal_validation" if bucket < validation_percent else "train"


def _concept(index: KnowledgeBaseIndex, code: str) -> tuple[str, str] | None:
    row = index.connection.execute(
        "SELECT preferred_name, concept_type FROM concepts WHERE code = ? LIMIT 1",
        (code,),
    ).fetchone()
    if row is None:
        return None
    return str(row["preferred_name"]), str(row["concept_type"])


def _pair_id(group_id: str, candidate_code: str, label: int) -> str:
    digest = hashlib.sha256(
        f"{group_id}\0{candidate_code}\0{label}".encode("utf-8")
    ).hexdigest()[:16]
    return f"{group_id}:{digest}"


def build_dataset(
    *,
    labels_dir: str | Path,
    icd_index: str | Path,
    rxnorm_index: str | Path,
    output_path: str | Path,
    report_path: str | Path,
    hard_negatives: int,
    validation_percent: int,
    seed: int,
) -> dict[str, Any]:
    labels_root = Path(labels_dir)
    parts = {part.casefold() for part in labels_root.parts}
    if not {"official_part2", "train", "labels"}.issubset(parts):
        raise ValueError("official reranker pairs must come from official_part2/train/labels")
    if parts.intersection({"dev", "final_holdout", "public_audit", "shadow_private"}):
        raise ValueError("refusing non-train labels for official reranker pairs")
    if hard_negatives < 1:
        raise ValueError("hard_negatives must be positive")
    if not 1 <= validation_percent <= 40:
        raise ValueError("validation_percent must be between 1 and 40")

    examples: dict[tuple[str, str, str], dict[str, str]] = {}
    occurrence_count = 0
    skipped = Counter()
    for label_path in sorted(labels_root.glob("*.json"), key=lambda path: path.name):
        entities = read_json(label_path)
        if not isinstance(entities, list):
            raise ValueError(f"{label_path} must contain one JSON list")
        for entity in entities:
            entity_type = str(entity.get("type", ""))
            if entity_type not in {DIAGNOSIS, MEDICATION}:
                continue
            candidates = entity.get("candidates")
            if not isinstance(candidates, list) or len(candidates) != 1:
                skipped["not_single_gold"] += 1
                continue
            mention = str(entity.get("text", ""))
            normalized = normalize_term(mention)
            if not normalized:
                skipped["empty_mention"] += 1
                continue
            vocabulary = "ICD10" if entity_type == DIAGNOSIS else "RXNORM"
            code = str(candidates[0])
            occurrence_count += 1
            examples.setdefault(
                (vocabulary, normalized, code),
                {
                    "vocabulary": vocabulary,
                    "entity_type": entity_type,
                    "mention": mention,
                    "normalized_mention": normalized,
                    "positive_code": code,
                },
            )

    rows: list[dict[str, Any]] = []
    split_codes: dict[str, set[tuple[str, str]]] = {
        "train": set(),
        "official_train_internal_validation": set(),
    }
    index_paths = {"ICD10": Path(icd_index), "RXNORM": Path(rxnorm_index)}
    for vocabulary, index_path in index_paths.items():
        with KnowledgeBaseIndex(index_path) as index:
            for key, example in sorted(examples.items()):
                if key[0] != vocabulary:
                    continue
                code = example["positive_code"]
                concept = _concept(index, code)
                if concept is None:
                    skipped["gold_code_missing_from_kb"] += 1
                    continue
                negatives = index.mine_hard_negatives(
                    example["mention"],
                    {code},
                    limit=hard_negatives,
                    min_score=0.0,
                )
                if not negatives:
                    skipped["no_hard_negative"] += 1
                    continue
                split = _concept_split(
                    vocabulary,
                    code,
                    seed=seed,
                    validation_percent=validation_percent,
                )
                split_codes[split].add((vocabulary, code))
                group_digest = hashlib.sha256(
                    f"{vocabulary}\0{example['normalized_mention']}\0{code}".encode("utf-8")
                ).hexdigest()[:20]
                group_id = f"official:{vocabulary.casefold()}:{group_digest}"
                preferred_name, concept_type = concept
                common = {
                    "group_id": group_id,
                    "dataset_role": "official_train",
                    "split": split,
                    "vocabulary": vocabulary,
                    "entity_type": example["entity_type"],
                    "mention": example["mention"],
                    "normalized_mention": example["normalized_mention"],
                    "positive_code": code,
                    "mention_language": "mixed_clinical",
                    "mention_term_type": "official_annotation",
                    "mention_source": "official_part2_train_only",
                }
                rows.append(
                    {
                        **common,
                        "pair_id": _pair_id(group_id, code, 1),
                        "candidate_code": code,
                        "candidate_name": preferred_name,
                        "candidate_type": concept_type,
                        "label": 1,
                        "retrieval_rank": 0,
                        "retrieval_score": 1.0,
                        "match_type": "official_gold_positive",
                    }
                )
                for rank, negative in enumerate(negatives, 1):
                    rows.append(
                        {
                            **common,
                            "pair_id": _pair_id(group_id, negative.code, 0),
                            "candidate_code": negative.code,
                            "candidate_name": negative.preferred_name,
                            "candidate_type": negative.concept_type,
                            "label": 0,
                            "retrieval_rank": rank,
                            "retrieval_score": round(float(negative.score), 8),
                            "match_type": "official_bm25_hard_negative",
                        }
                    )

    overlap = split_codes["train"] & split_codes["official_train_internal_validation"]
    if overlap:
        raise RuntimeError("concept codes leaked across official train internal split")
    rows.sort(key=lambda row: (row["split"], row["group_id"], -row["label"], row["candidate_code"]))
    if not rows or not all(split_codes.values()):
        raise ValueError("official candidate pair build produced an empty split")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )
    report = {
        "artifact_version": 1,
        "dataset_role": "official_train",
        "source_provenance": "official_part2_train_labels_and_locked_knowledge_bases",
        "dev_used": False,
        "final_holdout_used": False,
        "seed": seed,
        "validation_policy": "concept_code_hash_holdout",
        "validation_percent": validation_percent,
        "occurrence_count": occurrence_count,
        "unique_single_gold_mentions": len(examples),
        "pair_count": len(rows),
        "query_group_count": sum(row["label"] == 1 for row in rows),
        "split_pair_counts": dict(Counter(row["split"] for row in rows)),
        "split_concept_counts": {key: len(value) for key, value in split_codes.items()},
        "vocabulary_group_counts": dict(
            Counter(row["vocabulary"] for row in rows if row["label"] == 1)
        ),
        "skip_counts": dict(sorted(skipped.items())),
        "output_path": str(output).replace("\\", "/"),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    write_json(report_path, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", default="data/official_part2/train/labels")
    parser.add_argument("--icd-index", default="data/knowledge_base/icd10/index.sqlite3")
    parser.add_argument("--rxnorm-index", default="data/knowledge_base/rxnorm/index.sqlite3")
    parser.add_argument("--output-path", default="data/processed/reranker/official_part2_train_pairs_v1.jsonl")
    parser.add_argument("--report-path", default="logs/official_part2_train_reranker_pairs_v1.json")
    parser.add_argument("--hard-negatives", type=int, default=3)
    parser.add_argument("--validation-percent", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260718)
    args = parser.parse_args()
    report = build_dataset(**vars(args))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
