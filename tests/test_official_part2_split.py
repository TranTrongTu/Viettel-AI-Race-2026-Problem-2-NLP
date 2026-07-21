import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_official_part2 import prepare_official_part2


class OfficialPart2SplitTest(unittest.TestCase):
    def _write_pair(self, root: Path, stem: str, *, with_label: bool = True) -> None:
        input_dir = root / "source" / "input"
        labels_dir = root / "source" / "labels"
        input_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        text = f"Bệnh nhân {stem} ho."
        (input_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
        if with_label:
            start = text.index("ho")
            labels = [
                {
                    "text": "ho",
                    "type": "TRIỆU_CHỨNG",
                    "position": [start, start + 2],
                    "assertions": [],
                }
            ]
            (labels_dir / f"{stem}.json").write_text(
                json.dumps(labels, ensure_ascii=False), encoding="utf-8"
            )

    def test_split_is_deterministic_disjoint_and_valid(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for value in range(1, 11):
                self._write_pair(root, str(value))

            first = prepare_official_part2(
                input_dir=root / "source" / "input",
                labels_dir=root / "source" / "labels",
                output_root=root / "first",
                train_count=6,
                dev_count=2,
                holdout_count=2,
                seed=17,
            )
            second = prepare_official_part2(
                input_dir=root / "source" / "input",
                labels_dir=root / "source" / "labels",
                output_root=root / "second",
                train_count=6,
                dev_count=2,
                holdout_count=2,
                seed=17,
            )

            first_sets = {
                name: set(first["splits"][name]["stems"])
                for name in ("train", "dev", "final_holdout")
            }
            second_sets = {
                name: set(second["splits"][name]["stems"])
                for name in ("train", "dev", "final_holdout")
            }
            self.assertEqual(first_sets, second_sets)
            self.assertFalse(first_sets["train"] & first_sets["dev"])
            self.assertFalse(first_sets["train"] & first_sets["final_holdout"])
            self.assertFalse(first_sets["dev"] & first_sets["final_holdout"])
            self.assertEqual(set().union(*first_sets.values()), {str(i) for i in range(1, 11)})
            self.assertTrue(first["splits"]["final_holdout"]["sealed"])
            self.assertEqual(first["splits"]["train"]["entity_count"], 6)
            train_metadata = json.loads(
                (root / "first" / "train" / "dataset_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            holdout_metadata = json.loads(
                (root / "first" / "final_holdout" / "dataset_metadata.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(train_metadata["dataset_role"], "official_train")
            self.assertEqual(holdout_metadata["dataset_role"], "official_final_holdout")
            self.assertTrue(holdout_metadata["sealed"])

    def test_rejects_mismatched_input_and_label_stems(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self._write_pair(root, "1")
            self._write_pair(root, "2", with_label=False)

            with self.assertRaisesRegex(ValueError, "stems do not match"):
                prepare_official_part2(
                    input_dir=root / "source" / "input",
                    labels_dir=root / "source" / "labels",
                    output_root=root / "split",
                    train_count=1,
                    dev_count=1,
                    holdout_count=0,
                    seed=17,
                )


if __name__ == "__main__":
    unittest.main()
