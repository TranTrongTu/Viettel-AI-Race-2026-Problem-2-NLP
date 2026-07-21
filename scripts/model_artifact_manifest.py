"""Create or verify a checksum manifest for one local model artifact directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import read_json, write_json


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_model_manifest(
    model_dir: str | Path,
    manifest_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    root = Path(model_dir)
    target = Path(manifest_path)
    if not root.is_dir():
        raise FileNotFoundError(f"model directory not found: {root}")
    if target.exists() and not force:
        raise FileExistsError(f"manifest already exists: {target}; pass force=True")
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.resolve() != target.resolve()
    ]
    if not files:
        raise ValueError(f"model directory has no files: {root}")
    metadata_path = next(
        (
            path
            for path in (
                root / "assertion_metadata.json",
                root / "reranker_metadata.json",
                root / "ner_metadata.json",
            )
            if path.is_file()
        ),
        None,
    )
    metadata = read_json(metadata_path) if metadata_path is not None else {}
    summary = {}
    if isinstance(metadata, dict):
        summary = {
            key: metadata.get(key)
            for key in (
                "experiment_name",
                "best_epoch",
                "optimizer_steps",
                "selected_thresholds",
                "selected_hybrid_alpha",
                "max_train_steps_override",
            )
        }
    manifest = {
        "manifest_version": 1,
        "model_dir": str(root).replace("\\", "/"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(files),
        "total_size": sum(path.stat().st_size for path in files),
        "metadata_summary": summary,
        "files": [
            {
                "path": str(path.relative_to(root)).replace("\\", "/"),
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ],
    }
    write_json(target, manifest)
    return manifest


def verify_model_manifest(
    model_dir: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    root = Path(model_dir)
    target = Path(manifest_path)
    manifest = read_json(target)
    if not isinstance(manifest, dict) or manifest.get("manifest_version") != 1:
        raise ValueError("unsupported model artifact manifest")
    raw_files = manifest.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        raise ValueError("model artifact manifest has no files")
    issues: list[str] = []
    expected_paths: set[str] = set()
    for entry in raw_files:
        if not isinstance(entry, dict):
            issues.append("invalid manifest file entry")
            continue
        relative = str(entry.get("path", ""))
        expected_paths.add(relative)
        path = root / relative
        if not path.is_file():
            issues.append(f"missing file: {relative}")
            continue
        if path.stat().st_size != entry.get("size"):
            issues.append(f"size mismatch: {relative}")
        if _sha256(path) != entry.get("sha256"):
            issues.append(f"sha256 mismatch: {relative}")
    actual_paths = {
        str(path.relative_to(root)).replace("\\", "/")
        for path in root.rglob("*")
        if path.is_file() and path.resolve() != target.resolve()
    }
    for relative in sorted(actual_paths - expected_paths):
        issues.append(f"unexpected file: {relative}")
    return {
        "valid": not issues,
        "file_count": len(expected_paths),
        "issues": issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--manifest-path")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    manifest_path = args.manifest_path or str(Path(args.model_dir) / "artifact_manifest.json")
    try:
        if args.verify:
            result = verify_model_manifest(args.model_dir, manifest_path)
            print(json.dumps(result, ensure_ascii=False, sort_keys=True))
            return 0 if result["valid"] else 1
        manifest = create_model_manifest(
            args.model_dir,
            manifest_path,
            force=args.force,
        )
    except Exception as exc:
        print(f"Model manifest operation failed: {exc}", file=sys.stderr)
        return 1
    print(f"files={manifest['file_count']}")
    print(f"total_size={manifest['total_size']}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
