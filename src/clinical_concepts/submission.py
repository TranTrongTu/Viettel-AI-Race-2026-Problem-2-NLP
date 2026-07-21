"""Strict output-set validation and deterministic submission packaging."""

from __future__ import annotations

import hashlib
import time
import zipfile
from pathlib import Path
from typing import Any

from clinical_concepts.io import iter_input_files, read_input_text, read_json, write_json
from clinical_concepts.validator import validate_output_entities


def _numeric_sort(path: Path) -> tuple[int, int | str]:
    try:
        return (0, int(path.stem))
    except ValueError:
        return (1, path.name)


def validate_output_directory(
    input_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    input_paths = iter_input_files(input_dir)
    output_root = Path(output_dir)
    expected = {path.stem: path for path in input_paths}
    issues: list[str] = []
    if not input_paths:
        issues.append(f"no input .txt files found in {Path(input_dir)}")
    if not output_root.is_dir():
        return {
            "valid": False,
            "input_count": len(input_paths),
            "output_count": 0,
            "issues": [f"output directory not found: {output_root}"],
        }
    direct_items = list(output_root.iterdir())
    output_paths = {
        path.stem: path
        for path in direct_items
        if path.is_file() and path.suffix.casefold() == ".json"
    }
    unexpected_items = sorted(
        path.name
        for path in direct_items
        if path.is_dir() or path.suffix.casefold() != ".json"
    )
    if unexpected_items:
        issues.append(f"unexpected output items: {unexpected_items}")
    missing = sorted(set(expected) - set(output_paths))
    extra = sorted(set(output_paths) - set(expected))
    if missing:
        issues.append(f"missing output stems: {missing}")
    if extra:
        issues.append(f"extra output stems: {extra}")
    for stem in sorted(set(expected) & set(output_paths)):
        output_path = output_paths[stem]
        try:
            entities = read_json(output_path)
        except Exception as exc:
            issues.append(f"{output_path.name}: invalid JSON: {exc}")
            continue
        entity_issues = validate_output_entities(
            entities, read_input_text(expected[stem])
        )
        issues.extend(
            f"{output_path.name}:{issue.path}: {issue.message}"
            for issue in entity_issues
        )
    return {
        "valid": not issues,
        "input_count": len(input_paths),
        "output_count": len(output_paths),
        "issues": issues,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_archive(temporary: Path, target: Path, *, force: bool) -> None:
    if target.exists() and force:
        for attempt in range(5):
            try:
                target.unlink()
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.1 * (attempt + 1))
    temporary.replace(target)


def create_submission_archive(
    *,
    input_dir: str | Path,
    output_dir: str | Path,
    zip_path: str | Path,
    report_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    validation = validate_output_directory(input_dir, output_dir)
    if not validation["valid"]:
        raise ValueError(f"cannot package invalid output set: {validation['issues']}")
    output_root = Path(output_dir)
    target = Path(zip_path)
    if output_root.resolve() in target.resolve().parents:
        raise ValueError("submission zip must not be created inside output directory")
    if target.exists() and not force:
        raise FileExistsError(f"submission archive exists: {target}; pass force=True")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    output_paths = sorted(output_root.glob("*.json"), key=_numeric_sort)
    try:
        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
            compresslevel=9,
        ) as archive:
            for path in output_paths:
                info = zipfile.ZipInfo(f"output/{path.name}")
                info.date_time = (1980, 1, 1, 0, 0, 0)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        _replace_archive(temporary, target, force=force)
    finally:
        if temporary.exists():
            temporary.unlink()
    report = {
        "report_version": 1,
        "archive_path": str(target).replace("\\", "/"),
        "archive_sha256": _sha256(target),
        "archive_size": target.stat().st_size,
        "file_count": len(output_paths),
        "member_root": "output/",
        "deterministic_timestamp": "1980-01-01T00:00:00",
        "validation": validation,
    }
    if report_path is not None:
        write_json(report_path, report)
    return report
