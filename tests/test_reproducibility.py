from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from clinical_concepts.reproducibility import (
    build_reproducibility_manifest,
    collect_release_files,
    load_release_inventory,
    verify_locked_dependencies,
    verify_reproducibility_manifest,
)
from clinical_concepts.io import write_json


class ReproducibilityTest(unittest.TestCase):
    def test_manifest_is_deterministic_and_detects_tampering(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "artifact.txt").write_text("stable", encoding="utf-8")
            inventory_path = root / "inventory.json"
            manifest_path = root / "manifest.json"
            write_json(
                inventory_path,
                {
                    "schema_version": 1,
                    "release_name": "fixture-v1",
                    "include": [
                        {"category": "fixture", "path": "artifact.txt"},
                        {"category": "configuration", "path": "inventory.json"},
                    ],
                },
            )

            first = build_reproducibility_manifest(root, inventory_path)
            second = build_reproducibility_manifest(root, inventory_path)
            self.assertEqual(first, second)
            write_json(manifest_path, first)
            self.assertTrue(
                verify_reproducibility_manifest(
                    root, inventory_path, manifest_path
                )["valid"]
            )

            (root / "artifact.txt").write_text("changed", encoding="utf-8")
            report = verify_reproducibility_manifest(
                root, inventory_path, manifest_path
            )
            self.assertFalse(report["valid"])
            self.assertTrue(any("mismatch" in issue for issue in report["issues"]))

    def test_protected_data_cannot_enter_release_inventory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            protected = root / "data" / "manual_holdout_v1"
            protected.mkdir(parents=True)
            (protected / "1.txt").write_text("sealed", encoding="utf-8")
            inventory_path = root / "inventory.json"
            write_json(
                inventory_path,
                {
                    "schema_version": 1,
                    "release_name": "fixture-v1",
                    "include": [
                        {
                            "category": "bad",
                            "path": "data/manual_holdout_v1/1.txt",
                        }
                    ],
                },
            )
            inventory = load_release_inventory(inventory_path)
            with self.assertRaisesRegex(ValueError, "protected"):
                collect_release_files(root, inventory)

    def test_dependency_verifier_reports_missing_distribution(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            lock = Path(temp_dir) / "requirements-lock.txt"
            lock.write_text(
                "codex-package-that-does-not-exist==1.0\n", encoding="utf-8"
            )
            report = verify_locked_dependencies(lock)
            self.assertFalse(report["valid"])
            self.assertIn("not installed", report["issues"][0])


if __name__ == "__main__":
    unittest.main()
