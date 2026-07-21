import unittest
from pathlib import Path

from scripts.inspect_test import build_report


ROOT = Path(__file__).resolve().parents[1]


class PublicTestIsolationTest(unittest.TestCase):
    def test_production_source_does_not_reference_public_audit(self):
        forbidden = (
            "data/public_audit",
            "data\\public_audit",
            "annotation_specs.json",
            "NOISE_REPLACEMENTS",
        )

        for path in (ROOT / "src").rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            for value in forbidden:
                self.assertNotIn(value, source, f"{path} references {value!r}")

    def test_public_inspection_report_is_aggregate_only(self):
        report = build_report(ROOT / "input")

        self.assertEqual(report["file_count"], 100)
        self.assertNotIn("files", report)
        self.assertNotIn("input_dir", report)
        self.assertIn("structural_feature_totals", report)


if __name__ == "__main__":
    unittest.main()
