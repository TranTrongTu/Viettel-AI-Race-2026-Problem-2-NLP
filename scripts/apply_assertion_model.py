"""Apply a local assertion classifier to an existing validated prediction set."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.assertions.classifier import TransformerAssertionClassifier
from clinical_concepts.entity_extraction.supervised_lexicon import SupervisedEntityLexicon
from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.schema import InternalSpan
from clinical_concepts.validator import validate_output_entities


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--entity-lexicon")
    parser.add_argument("--memory-minimum-agreement", type=float)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if (args.entity_lexicon is None) != (args.memory_minimum_agreement is None):
        raise ValueError("assertion memory requires both lexicon and agreement")
    classifier = TransformerAssertionClassifier(
        args.model_dir,
        device=args.device,
        batch_size=args.batch_size,
    )
    memory = (
        SupervisedEntityLexicon(args.entity_lexicon)
        if args.entity_lexicon is not None
        else None
    )
    output_root = Path(args.output_dir)
    predicted = 0
    memory_overrides = 0
    for input_path in iter_input_files(args.input_dir):
        prediction_path = Path(args.prediction_dir) / f"{input_path.stem}.json"
        text = read_input_text(input_path)
        entities = read_json(prediction_path)
        issues = validate_output_entities(entities, text)
        if issues:
            raise ValueError(f"invalid predictions in {prediction_path}: {issues[:3]}")
        spans = [
            InternalSpan(
                start=int(entity["position"][0]),
                end=int(entity["position"][1]),
                text=str(entity["text"]),
                type=str(entity["type"]),
                source="existing_prediction",
                confidence=1.0,
            )
            for entity in entities
        ]
        predictions = classifier.predict(text, spans)
        for entity in entities:
            key = (
                int(entity["position"][0]),
                int(entity["position"][1]),
                str(entity["type"]),
            )
            prediction = predictions.get(key)
            if prediction is not None:
                entity["assertions"] = list(prediction.assertions)
                predicted += 1
            if memory is not None:
                memorized = memory.assertions(
                    str(entity["text"]),
                    str(entity["type"]),
                    minimum_agreement=float(args.memory_minimum_agreement),
                )
                if memorized is not None and memorized != entity["assertions"]:
                    entity["assertions"] = memorized
                    memory_overrides += 1
        write_json(output_root / prediction_path.name, entities)
    print(
        f"model_predictions={predicted} memory_overrides={memory_overrides} "
        f"output={output_root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
