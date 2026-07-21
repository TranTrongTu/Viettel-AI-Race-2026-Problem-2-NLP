import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.validator import validate_output_entities
from scripts.generate_synthetic_data import generate_all, validate_concept_holdout
from scripts.run_robustness_tests import evaluate_shadow


class SyntheticDataTest(unittest.TestCase):
    def test_generation_is_deterministic_and_offsets_are_valid(self):
        with tempfile.TemporaryDirectory() as first_dir, tempfile.TemporaryDirectory() as second_dir:
            first = Path(first_dir)
            second = Path(second_dir)
            first_results = generate_all(
                first,
                train_count=6,
                dev_count=4,
                shadow_count=3,
                seed=17,
            )
            second_results = generate_all(
                second,
                train_count=6,
                dev_count=4,
                shadow_count=3,
                seed=17,
            )

            self.assertEqual(first_results, second_results)
            self.assertEqual(
                (first / "synthetic" / "train" / "input" / "0001.txt").read_text(
                    encoding="utf-8"
                ),
                (second / "synthetic" / "train" / "input" / "0001.txt").read_text(
                    encoding="utf-8"
                ),
            )

            for split_root in (
                first / "synthetic" / "train",
                first / "dev",
                first / "shadow_private",
            ):
                for input_path in (split_root / "input").glob("*.txt"):
                    text = input_path.read_text(encoding="utf-8")
                    labels = json.loads(
                        (split_root / "labels" / f"{input_path.stem}.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(validate_output_entities(labels, text), [])

    def test_template_families_are_disjoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            results = generate_all(
                temp_dir,
                train_count=3,
                dev_count=2,
                shadow_count=2,
                seed=23,
            )

            train = set(results["train"]["template_families"])
            dev = set(results["dev"]["template_families"])
            shadow = set(results["shadow"]["template_families"])
            self.assertFalse(train & dev)
            self.assertFalse(train & shadow)
            self.assertFalse(dev & shadow)

    def test_concept_partitions_are_disjoint(self):
        validate_concept_holdout()

    def test_shadow_evaluation_returns_aggregate_score(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            generate_all(
                root,
                train_count=3,
                dev_count=2,
                shadow_count=2,
                seed=29,
            )

            def perfect_extractor(text):
                input_paths = list((root / "shadow_private" / "input").glob("*.txt"))
                matching_path = next(path for path in input_paths if path.read_text(encoding="utf-8") == text)
                return json.loads(
                    (
                        root
                        / "shadow_private"
                        / "labels"
                        / f"{matching_path.stem}.json"
                    ).read_text(encoding="utf-8")
                )

            score = evaluate_shadow(
                root / "shadow_private" / "input",
                root / "shadow_private" / "labels",
                root / "shadow_private" / "dataset_metadata.json",
                extractor=perfect_extractor,
            )

            self.assertEqual(score.file_count, 2)
            self.assertEqual(score.final_score, 1.0)


if __name__ == "__main__":
    unittest.main()
