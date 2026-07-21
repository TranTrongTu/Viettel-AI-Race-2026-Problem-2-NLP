import tempfile
import unittest
from pathlib import Path

from scripts.model_artifact_manifest import (
    create_model_manifest,
    verify_model_manifest,
)


class ModelArtifactManifestTest(unittest.TestCase):
    def test_create_verify_and_detect_change(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "model"
            root.mkdir()
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "weights.bin").write_bytes(b"weights")
            manifest_path = root / "artifact_manifest.json"

            manifest = create_model_manifest(root, manifest_path)
            valid = verify_model_manifest(root, manifest_path)

            self.assertEqual(manifest["file_count"], 2)
            self.assertTrue(valid["valid"])
            (root / "weights.bin").write_bytes(b"changed")
            invalid = verify_model_manifest(root, manifest_path)
            self.assertFalse(invalid["valid"])
            self.assertTrue(any("mismatch" in issue for issue in invalid["issues"]))


if __name__ == "__main__":
    unittest.main()
