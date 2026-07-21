"""Build a provenance-bearing entity and positive candidate memory from train."""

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

from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.validator import validate_output_entities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-root", default="data/official_part2/train")
    parser.add_argument(
        "--output-path",
        default="data/knowledge_base/official_part2/entity_lexicon_v1.json",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _digest_files(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda value: value.as_posix()):
        digest.update(path.name.encode("utf-8"))
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def build_lexicon(train_root: str | Path) -> dict[str, Any]:
    root = Path(train_root)
    input_paths = iter_input_files(root / "input")
    if not input_paths:
        raise ValueError(f"no training documents found under {root}")
    type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    assertion_counts: dict[tuple[str, str], Counter[tuple[str, ...]]] = defaultdict(Counter)
    candidate_counts: dict[tuple[str, str], Counter[tuple[str, ...]]] = defaultdict(Counter)
    source_paths: list[Path] = []
    entity_count = 0
    for input_path in input_paths:
        label_path = root / "labels" / f"{input_path.stem}.json"
        text = read_input_text(input_path)
        entities = read_json(label_path)
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"invalid labels in {label_path}: {issues[:3]}")
        source_paths.extend((input_path, label_path))
        for entity in entities:
            normalized = normalize_term(str(entity["text"]).strip())
            if not normalized:
                continue
            entity_type = str(entity["type"])
            entity_count += 1
            type_counts[normalized][entity_type] += 1
            assertions = tuple(sorted(str(value) for value in entity.get("assertions", [])))
            assertion_counts[(normalized, entity_type)][assertions] += 1
            candidates = tuple(sorted(str(value) for value in entity.get("candidates", [])))
            if candidates:
                candidate_counts[(normalized, entity_type)][candidates] += 1

    entries: list[dict[str, Any]] = []
    for normalized, counts in sorted(type_counts.items()):
        total = sum(counts.values())
        for entity_type, type_count in sorted(counts.items()):
            assertion_counter = assertion_counts[(normalized, entity_type)]
            top_assertions, top_assertion_count = assertion_counter.most_common(1)[0]
            candidate_counter = candidate_counts.get((normalized, entity_type), Counter())
            candidate_memory = None
            if candidate_counter:
                top_candidates, top_candidate_count = candidate_counter.most_common(1)[0]
                positive_count = sum(candidate_counter.values())
                candidate_memory = {
                    "candidates": list(top_candidates),
                    "agreement": top_candidate_count / positive_count,
                    "positive_count": positive_count,
                }
            entries.append(
                {
                    "normalized": normalized,
                    "type": entity_type,
                    "type_count": type_count,
                    "total_alias_count": total,
                    "type_purity": type_count / total,
                    "assertion_memory": {
                        "assertions": list(top_assertions),
                        "agreement": top_assertion_count / type_count,
                    },
                    "candidate_memory": candidate_memory,
                }
            )

    return {
        "artifact_version": 1,
        "artifact_role": "supervised_train_entity_lexicon",
        "source_dataset": "organizer_official_part2",
        "source_dataset_role": "official_train",
        "contains_dev_or_holdout_labels": False,
        "source_root": str(root).replace("\\", "/"),
        "source_sha256": _digest_files(source_paths),
        "document_count": len(input_paths),
        "entity_count": entity_count,
        "normalized_alias_count": len(type_counts),
        "entry_count": len(entries),
        "entries": entries,
    }


def main() -> int:
    args = parse_args()
    target = Path(args.output_path)
    if target.exists() and not args.force:
        raise FileExistsError(f"refusing to replace {target}; pass --force")
    artifact = build_lexicon(args.train_root)
    write_json(target, artifact)
    print(
        f"documents={artifact['document_count']} entities={artifact['entity_count']} "
        f"entries={artifact['entry_count']} output={target}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
