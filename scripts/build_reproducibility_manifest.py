"""Build the deterministic Phase 7 release manifest from an allowlist."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.reproducibility import write_reproducibility_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", default="configs/release_inventory_v5.json"
    )
    parser.add_argument(
        "--output",
        default="release/phase7-v5/reproducibility_manifest.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        manifest = write_reproducibility_manifest(
            ROOT,
            args.inventory,
            args.output,
            force=args.force,
        )
    except Exception as exc:
        print(f"Reproducibility manifest build failed: {exc}", file=sys.stderr)
        return 1
    print(f"release={manifest['release_name']}")
    print(f"files={manifest['file_count']}")
    print(f"total_size={manifest['total_size']}")
    print(f"aggregate_sha256={manifest['aggregate_sha256']}")
    print(f"manifest={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
