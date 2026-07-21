"""Apply positive-only official-train candidate memory to existing predictions."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.entity_extraction.supervised_lexicon import SupervisedEntityLexicon
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.schema import CANDIDATE_ENTITY_TYPES
from clinical_concepts.validator import validate_output_entities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--entity-lexicon", required=True)
    parser.add_argument("--minimum-candidate-agreement", type=float, default=0.75)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    memory = SupervisedEntityLexicon(
        args.entity_lexicon,
        minimum_candidate_agreement=args.minimum_candidate_agreement,
    )
    output_root = Path(args.output_dir)
    changed = 0
    entity_count = 0
    for input_path in iter_input_files(args.input_dir):
        prediction_path = Path(args.prediction_dir) / f"{input_path.stem}.json"
        entities = read_json(prediction_path)
        text = read_input_text(input_path)
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"invalid predictions in {prediction_path}: {issues[:3]}")
        for entity in entities:
            entity_count += 1
            if entity["type"] not in CANDIDATE_ENTITY_TYPES:
                continue
            candidates = memory.candidates(str(entity["text"]), str(entity["type"]))
            if candidates is not None and candidates != entity.get("candidates", []):
                entity["candidates"] = candidates
                changed += 1
        write_json(output_root / prediction_path.name, entities)
    print(f"entities={entity_count} candidate_overrides={changed} output={output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
