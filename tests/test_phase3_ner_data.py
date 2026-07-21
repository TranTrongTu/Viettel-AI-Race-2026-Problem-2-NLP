from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from scripts.generate_phase3_ner_data import (
    LABS,
    SYMPTOMS,
    load_icd_diagnoses,
    load_rxnorm_medications,
    validate_manual_lexicons,
)


class Phase3NerDataTest(unittest.TestCase):
    def test_manual_lexicons_do_not_overlap_dev_or_shadow(self):
        validate_manual_lexicons()
        self.assertGreaterEqual(len(SYMPTOMS), 30)
        self.assertGreaterEqual(len(LABS), 25)

    def test_kb_pool_loaders_require_real_read_only_indexes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing = Path(temp_dir) / "missing.sqlite3"
            with self.assertRaises(Exception):
                load_icd_diagnoses(missing, limit=1, seed=1)
            with self.assertRaises(Exception):
                load_rxnorm_medications(missing, limit=1, seed=1)


if __name__ == "__main__":
    unittest.main()
