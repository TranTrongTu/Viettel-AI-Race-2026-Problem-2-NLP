import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clinical_concepts.transformers_compat import load_local_fast_tokenizer


class _FakeTokenizer:
    def __init__(self) -> None:
        self.name_or_path = "temporary"
        self.init_kwargs = {"name_or_path": "temporary"}


class TransformersCompatibilityTests(unittest.TestCase):
    def test_sanitizes_saved_mistral_flag_without_mutating_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "model"
            root.mkdir()
            original = {"tokenizer_class": "BertTokenizer", "fix_mistral_regex": True}
            (root / "tokenizer_config.json").write_text(
                json.dumps(original), encoding="utf-8"
            )
            (root / "config.json").write_text(
                json.dumps({"model_type": "bert"}), encoding="utf-8"
            )
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")

            def fake_load(path: Path, **kwargs: object) -> _FakeTokenizer:
                loaded = json.loads(
                    (Path(path) / "tokenizer_config.json").read_text(encoding="utf-8")
                )
                self.assertNotIn("fix_mistral_regex", loaded)
                self.assertTrue(kwargs["local_files_only"])
                return _FakeTokenizer()

            with patch("transformers.AutoTokenizer.from_pretrained", side_effect=fake_load):
                tokenizer = load_local_fast_tokenizer(root)

            self.assertEqual(
                json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8")),
                original,
            )
            self.assertEqual(tokenizer.name_or_path, str(root))
            self.assertEqual(tokenizer.init_kwargs["name_or_path"], str(root))


if __name__ == "__main__":
    unittest.main()
