"""Deterministic Phase 7 release manifests and offline environment checks."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
from typing import Any

from clinical_concepts.io import read_json, write_json
from clinical_concepts.runtime import PROTECTED_ARTIFACT_PARTS, sha256_file


PROHIBITED_RELEASE_PARTS = frozenset(
    set(PROTECTED_ARTIFACT_PARTS)
    | {
        "input",
        "output",
        "outputs",
        "release",
        "__pycache__",
        ".git",
    }
)
_LOCK_LINE = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;]+)$")


def _portable(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _validate_relative_path(value: str) -> None:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"release path must stay inside the project: {value}")
    parts = tuple(part.casefold() for part in path.parts)
    prohibited = set(PROHIBITED_RELEASE_PARTS.intersection(parts))
    if parts and parts[0] in {"data", "logs", "output", "outputs"}:
        prohibited.update(part for part in parts if "candidate_holdout" in part)
    if prohibited:
        raise ValueError(
            f"release inventory points to protected/generated data: {sorted(prohibited)}"
        )


def load_release_inventory(path: str | Path) -> dict[str, Any]:
    inventory = read_json(path)
    if not isinstance(inventory, dict) or inventory.get("schema_version") != 1:
        raise ValueError("unsupported release inventory schema")
    if not isinstance(inventory.get("release_name"), str):
        raise ValueError("release inventory requires release_name")
    includes = inventory.get("include")
    if not isinstance(includes, list) or not includes:
        raise ValueError("release inventory requires a non-empty include list")
    return inventory


def collect_release_files(
    project_root: str | Path,
    inventory: dict[str, Any],
) -> dict[str, str]:
    """Resolve the allowlist into ``relative_path -> category`` without hashing."""

    root = Path(project_root).resolve()
    collected: dict[str, str] = {}
    for index, spec in enumerate(inventory["include"]):
        if not isinstance(spec, dict):
            raise ValueError(f"invalid include entry at index {index}")
        category = spec.get("category")
        if not isinstance(category, str) or not category:
            raise ValueError(f"include entry {index} requires category")
        selectors = [key for key in ("path", "glob") if key in spec]
        if len(selectors) != 1:
            raise ValueError(f"include entry {index} requires exactly one path or glob")
        selector = selectors[0]
        value = spec[selector]
        if not isinstance(value, str) or not value:
            raise ValueError(f"include entry {index} has an invalid {selector}")
        _validate_relative_path(value)
        if selector == "path":
            candidates = [root / value]
        else:
            candidates = sorted(root.glob(value))
            if not candidates:
                raise FileNotFoundError(f"release glob matched no files: {value}")

        file_count = 0
        for candidate in candidates:
            if not candidate.is_file():
                if selector == "path":
                    raise FileNotFoundError(f"required release file not found: {value}")
                continue
            resolved = candidate.resolve()
            try:
                relative = resolved.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"release file escapes the project: {candidate}") from exc
            portable = _portable(relative)
            _validate_relative_path(portable)
            previous = collected.get(portable)
            if previous is not None and previous != category:
                raise ValueError(
                    f"release file has conflicting categories: {portable} "
                    f"({previous}, {category})"
                )
            collected[portable] = category
            file_count += 1
        if file_count == 0:
            raise FileNotFoundError(f"release selector matched no files: {value}")
    return dict(sorted(collected.items()))


def build_reproducibility_manifest(
    project_root: str | Path,
    inventory_path: str | Path,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    inventory_source = Path(inventory_path).resolve()
    inventory = load_release_inventory(inventory_source)
    files = collect_release_files(root, inventory)
    entries = []
    for relative, category in files.items():
        path = root / relative
        entries.append(
            {
                "path": relative,
                "category": category,
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    aggregate_sha256 = hashlib.sha256(_canonical_bytes(entries)).hexdigest()
    try:
        inventory_relative = _portable(inventory_source.relative_to(root))
    except ValueError as exc:
        raise ValueError("release inventory must be inside the project") from exc
    return {
        "manifest_version": 1,
        "release_name": inventory["release_name"],
        "inventory_path": inventory_relative,
        "inventory_sha256": sha256_file(inventory_source),
        "file_count": len(entries),
        "total_size": sum(entry["size"] for entry in entries),
        "aggregate_sha256": aggregate_sha256,
        "files": entries,
    }


def write_reproducibility_manifest(
    project_root: str | Path,
    inventory_path: str | Path,
    manifest_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    target = Path(manifest_path)
    if target.exists() and not force:
        raise FileExistsError(f"release manifest already exists: {target}; pass --force")
    manifest = build_reproducibility_manifest(project_root, inventory_path)
    write_json(target, manifest)
    return manifest


def verify_reproducibility_manifest(
    project_root: str | Path,
    inventory_path: str | Path,
    manifest_path: str | Path,
) -> dict[str, Any]:
    issues: list[str] = []
    try:
        expected = build_reproducibility_manifest(project_root, inventory_path)
    except Exception as exc:
        return {"valid": False, "issues": [str(exc)], "file_count": 0}
    actual = read_json(manifest_path)
    if not isinstance(actual, dict) or actual.get("manifest_version") != 1:
        return {
            "valid": False,
            "issues": ["unsupported reproducibility manifest"],
            "file_count": 0,
        }

    for field in (
        "release_name",
        "inventory_path",
        "inventory_sha256",
        "file_count",
        "total_size",
        "aggregate_sha256",
    ):
        if actual.get(field) != expected[field]:
            issues.append(f"manifest {field} mismatch")

    actual_entries = {
        entry.get("path"): entry
        for entry in actual.get("files", [])
        if isinstance(entry, dict) and isinstance(entry.get("path"), str)
    }
    expected_entries = {entry["path"]: entry for entry in expected["files"]}
    for relative in sorted(expected_entries.keys() - actual_entries.keys()):
        issues.append(f"manifest is missing file: {relative}")
    for relative in sorted(actual_entries.keys() - expected_entries.keys()):
        issues.append(f"manifest has unexpected file: {relative}")
    for relative in sorted(expected_entries.keys() & actual_entries.keys()):
        expected_entry = expected_entries[relative]
        actual_entry = actual_entries[relative]
        for field in ("category", "size", "sha256"):
            if actual_entry.get(field) != expected_entry[field]:
                issues.append(f"{field} mismatch: {relative}")
    return {
        "valid": not issues,
        "issues": issues,
        "file_count": len(expected_entries),
        "total_size": expected["total_size"],
        "aggregate_sha256": expected["aggregate_sha256"],
    }


def verify_locked_dependencies(lock_path: str | Path) -> dict[str, Any]:
    issues: list[str] = []
    checked: dict[str, str] = {}
    for line_number, raw in enumerate(
        Path(lock_path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LOCK_LINE.fullmatch(line)
        if match is None:
            issues.append(f"unsupported lock entry at line {line_number}: {line}")
            continue
        name, expected = match.groups()
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            issues.append(f"dependency not installed: {name}=={expected}")
            continue
        checked[name] = actual
        if actual != expected:
            issues.append(
                f"dependency version mismatch: {name} expected {expected}, found {actual}"
            )
    return {"valid": not issues, "issues": issues, "checked": checked}
