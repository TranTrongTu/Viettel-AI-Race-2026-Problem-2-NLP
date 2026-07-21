"""Run the offline Phase 7 release, dependency, and production artifact gates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json
from clinical_concepts.reproducibility import (
    verify_locked_dependencies,
    verify_reproducibility_manifest,
)
from clinical_concepts.runtime import load_phase6_config, verify_phase6_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory", default="configs/release_inventory_v5.json"
    )
    parser.add_argument(
        "--manifest",
        default="release/phase7-v5/reproducibility_manifest.json",
    )
    parser.add_argument(
        "--production-config", default="configs/phase7_production_v5.json"
    )
    parser.add_argument("--requirements-lock", default="requirements-lock.txt")
    parser.add_argument("--report-path")
    parser.add_argument("--skip-dependency-check", action="store_true")
    args = parser.parse_args()

    release_report = verify_reproducibility_manifest(
        ROOT, args.inventory, args.manifest
    )
    dependency_report = (
        {"valid": True, "issues": [], "checked": {}, "skipped": True}
        if args.skip_dependency_check
        else verify_locked_dependencies(args.requirements_lock)
    )
    artifact_issues: list[str] = []
    try:
        artifact_report = verify_phase6_artifacts(
            load_phase6_config(args.production_config)
        )
    except Exception as exc:
        artifact_report = {"strict": True, "verified": False, "artifacts": {}}
        artifact_issues.append(str(exc))
    valid = bool(
        release_report["valid"]
        and dependency_report["valid"]
        and artifact_report.get("verified")
        and not artifact_issues
    )
    report = {
        "report_version": 1,
        "valid": valid,
        "release_manifest": release_report,
        "dependencies": dependency_report,
        "production_artifacts": artifact_report,
        "production_artifact_issues": artifact_issues,
    }
    if args.report_path:
        write_json(args.report_path, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
