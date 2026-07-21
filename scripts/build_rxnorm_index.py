"""Build a frozen RxNorm SQLite index from an official RRF release."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.knowledge_base.builders import build_rxnorm_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", default="data/external/rxnorm")
    parser.add_argument("--output-dir", default="data/knowledge_base/rxnorm")
    args = parser.parse_args()
    result = build_rxnorm_index(args.source_dir, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
