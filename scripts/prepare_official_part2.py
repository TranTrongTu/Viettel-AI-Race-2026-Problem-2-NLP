"""Validate and split the organizer-provided Part 2 labeled corpus."""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_input_text, read_json, write_json
from clinical_concepts.validator import validate_output_entities

SPLIT_ORDER = ("train", "dev", "final_holdout")
DATASET_ROLES = {
    "train": "official_train",
    "dev": "official_dev",
    "final_holdout": "official_final_holdout",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="input_part2/input/input")
    parser.add_argument("--labels-dir", default="input_part2/gt/output")
    parser.add_argument("--output-root", default="data/official_part2")
    parser.add_argument("--input-archive", default="input_part2/input.zip")
    parser.add_argument("--labels-archive", default="input_part2/gt.zip")
    parser.add_argument("--train-count", type=int, default=70)
    parser.add_argument("--dev-count", type=int, default=15)
    parser.add_argument("--holdout-count", type=int, default=15)
    parser.add_argument("--seed", type=int, default=20260718)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sort_stems(stems: set[str]) -> list[str]:
    def key(stem: str) -> tuple[int, int | str]:
        try:
            return (0, int(stem))
        except ValueError:
            return (1, stem)

    return sorted(stems, key=key)


def _files_by_stem(directory: Path, suffix: str) -> dict[str, Path]:
    files = list(directory.glob(f"*{suffix}"))
    by_stem = {path.stem: path for path in files}
    if len(by_stem) != len(files):
        raise ValueError(f"duplicate stems in {directory}")
    return by_stem


def _validate_source(
    input_dir: Path,
    labels_dir: Path,
) -> tuple[list[str], dict[str, Path], dict[str, Path], dict[str, list[dict[str, Any]]]]:
    inputs = _files_by_stem(input_dir, ".txt")
    labels = _files_by_stem(labels_dir, ".json")
    if not inputs:
        raise ValueError(f"no .txt files found in {input_dir}")
    if set(inputs) != set(labels):
        missing_labels = _sort_stems(set(inputs) - set(labels))
        missing_inputs = _sort_stems(set(labels) - set(inputs))
        raise ValueError(
            "input/label stems do not match: "
            f"missing_labels={missing_labels}, missing_inputs={missing_inputs}"
        )

    entities_by_stem: dict[str, list[dict[str, Any]]] = {}
    for stem in _sort_stems(set(inputs)):
        text = read_input_text(inputs[stem])
        entities = read_json(labels[stem])
        issues = validate_output_entities(entities, text)
        if issues:
            detail = "; ".join(f"{issue.path}: {issue.message}" for issue in issues[:5])
            raise ValueError(f"invalid labels for {stem}: {detail}")
        entities_by_stem[stem] = entities
    return _sort_stems(set(inputs)), inputs, labels, entities_by_stem


def _split_statistics(
    stems: list[str],
    entities_by_stem: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    type_counts: Counter[str] = Counter()
    assertion_counts: Counter[str] = Counter()
    entity_count = 0
    entities_with_candidates = 0
    entities_missing_candidates_key = 0
    for stem in stems:
        for entity in entities_by_stem[stem]:
            entity_count += 1
            type_counts[str(entity["type"])] += 1
            assertion_counts.update(str(value) for value in entity.get("assertions", []))
            if "candidates" not in entity:
                entities_missing_candidates_key += 1
            if entity.get("candidates"):
                entities_with_candidates += 1
    return {
        "document_count": len(stems),
        "entity_count": entity_count,
        "entity_type_counts": dict(sorted(type_counts.items())),
        "assertion_counts": dict(sorted(assertion_counts.items())),
        "entities_with_nonempty_candidates": entities_with_candidates,
        "entities_missing_candidates_key": entities_missing_candidates_key,
    }


def _archive_record(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return {
        "path": path.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def prepare_official_part2(
    *,
    input_dir: str | Path,
    labels_dir: str | Path,
    output_root: str | Path,
    train_count: int,
    dev_count: int,
    holdout_count: int,
    seed: int,
    input_archive: str | Path | None = None,
    labels_archive: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    input_path = Path(input_dir)
    labels_path = Path(labels_dir)
    output_path = Path(output_root)
    counts = (train_count, dev_count, holdout_count)
    if any(count < 0 for count in counts):
        raise ValueError("split counts must be non-negative")

    stems, inputs, labels, entities_by_stem = _validate_source(input_path, labels_path)
    if sum(counts) != len(stems):
        raise ValueError(
            f"split counts sum to {sum(counts)}, but the corpus has {len(stems)} documents"
        )

    resolved_output = output_path.resolve()
    for source in (input_path.resolve(), labels_path.resolve()):
        if resolved_output == source or resolved_output in source.parents:
            raise ValueError("output root must not replace a source directory")
    if output_path.exists():
        if not force:
            raise FileExistsError(f"{output_path} already exists; pass --force to rebuild it")
        shutil.rmtree(output_path)

    shuffled = list(stems)
    random.Random(seed).shuffle(shuffled)
    boundaries = (train_count, train_count + dev_count)
    split_stems = {
        "train": shuffled[: boundaries[0]],
        "dev": shuffled[boundaries[0] : boundaries[1]],
        "final_holdout": shuffled[boundaries[1] :],
    }

    for split_name in SPLIT_ORDER:
        for child in ("input", "labels"):
            (output_path / split_name / child).mkdir(parents=True, exist_ok=True)
        for stem in split_stems[split_name]:
            shutil.copy2(inputs[stem], output_path / split_name / "input" / f"{stem}.txt")
            shutil.copy2(labels[stem], output_path / split_name / "labels" / f"{stem}.json")
        write_json(
            output_path / split_name / "dataset_metadata.json",
            {
                "dataset_role": DATASET_ROLES[split_name],
                "source_provenance": "organizer_official_part2_labeled_release",
                "split_seed": seed,
                "sealed": split_name == "final_holdout",
                "parent_manifest": "data/official_part2/split_manifest.json",
            },
        )

    manifest: dict[str, Any] = {
        "dataset": "organizer_official_part2",
        "dataset_role": "supervised_train_dev_and_sealed_holdout",
        "seed": seed,
        "source": {
            "input_dir": input_path.as_posix(),
            "labels_dir": labels_path.as_posix(),
            "input_archive": _archive_record(Path(input_archive)) if input_archive else None,
            "labels_archive": _archive_record(Path(labels_archive)) if labels_archive else None,
        },
        "policy": {
            "train": "model fitting and data preparation",
            "dev": "baseline evaluation, model selection, and threshold tuning",
            "final_holdout": "sealed; evaluate only after freezing a candidate model version",
            "candidate_note": (
                "Empty or missing candidate annotations are retained as supplied and must not "
                "automatically be treated as verified negative mappings."
            ),
        },
        "splits": {},
    }
    for split_name in SPLIT_ORDER:
        selected = _sort_stems(set(split_stems[split_name]))
        manifest["splits"][split_name] = {
            "sealed": split_name == "final_holdout",
            "stems": selected,
            **_split_statistics(selected, entities_by_stem),
        }
    write_json(output_path / "split_manifest.json", manifest)
    return manifest


def main() -> int:
    args = parse_args()
    try:
        manifest = prepare_official_part2(
            input_dir=args.input_dir,
            labels_dir=args.labels_dir,
            output_root=args.output_root,
            train_count=args.train_count,
            dev_count=args.dev_count,
            holdout_count=args.holdout_count,
            seed=args.seed,
            input_archive=args.input_archive,
            labels_archive=args.labels_archive,
            force=args.force,
        )
    except Exception as exc:
        print(f"Preparation failed: {exc}", file=sys.stderr)
        return 1

    print(f"output_root={args.output_root}")
    for split_name in SPLIT_ORDER:
        split = manifest["splits"][split_name]
        print(
            f"{split_name}: documents={split['document_count']} "
            f"entities={split['entity_count']} sealed={str(split['sealed']).lower()}"
        )
    print(f"manifest={Path(args.output_root) / 'split_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
