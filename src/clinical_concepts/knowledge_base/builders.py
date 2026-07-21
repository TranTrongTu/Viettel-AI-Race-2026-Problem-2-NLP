"""Streaming builders for ICD-10 tables and RxNorm RRF releases."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from clinical_concepts.knowledge_base.storage import ConceptInput, KnowledgeBaseWriter


ICD_CODE_RE = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")
RXCUI_RE = re.compile(r"^[0-9]+$")
RXNCONSO_FIELDS = 18
RXNORM_TTY_RANK = {
    "SCD": 0,
    "SBD": 1,
    "GPCK": 2,
    "BPCK": 3,
    "SCDG": 4,
    "SBDG": 5,
    "SCDF": 6,
    "SBDF": 7,
    "SCDC": 8,
    "SBDC": 9,
    "MIN": 10,
    "PIN": 11,
    "IN": 12,
    "BN": 13,
    "DF": 14,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_files(source_dir: Path, suffixes: set[str]) -> list[dict[str, Any]]:
    return [
        {
            "path": str(path.relative_to(source_dir)).replace("\\", "/"),
            "size": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(source_dir.rglob("*"))
        if path.is_file() and path.suffix.casefold() in suffixes
    ]


def _write_build_manifest(output_dir: Path, payload: dict[str, Any]) -> None:
    (output_dir / "build_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _load_rxnorm_term_synonyms(source_dir: Path) -> dict[str, str]:
    """Load source-backed ingredient aliases used only for RxNorm queries."""

    replacements: dict[str, str] = {}
    for path in sorted(source_dir.rglob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict) or "term_synonyms" not in value:
            continue
        if value.get("schema_version") != 1:
            raise ValueError(f"{path}: unsupported term synonym schema")
        entries = value["term_synonyms"]
        if not isinstance(entries, list):
            raise ValueError(f"{path}: term_synonyms must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: each term synonym must be an object")
            canonical = str(entry.get("canonical", "")).strip().casefold()
            aliases = _string_list(entry.get("aliases"))
            if not canonical or not aliases:
                raise ValueError(f"{path}: canonical and aliases are required")
            for alias in aliases:
                normalized_alias = alias.casefold()
                previous = replacements.get(normalized_alias)
                if previous is not None and previous != canonical:
                    raise ValueError(
                        f"{path}: conflicting canonical terms for {normalized_alias}"
                    )
                replacements[normalized_alias] = canonical
    return replacements


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list | tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    if not isinstance(value, str):
        return [str(value).strip()] if str(value).strip() else []
    stripped = value.strip()
    if not stripped:
        return []
    if stripped.startswith("["):
        try:
            return _string_list(json.loads(stripped))
        except json.JSONDecodeError:
            pass
    delimiter = "|" if "|" in stripped else ";"
    return [item.strip() for item in stripped.split(delimiter) if item.strip()]


def _canonical_icd_record(raw: dict[str, Any], source_name: str) -> dict[str, Any] | None:
    lowered = {str(key).casefold(): value for key, value in raw.items()}
    code = str(lowered.get("code") or lowered.get("icd_code") or "").strip().upper()
    title = str(
        lowered.get("title")
        or lowered.get("preferred_name")
        or lowered.get("name")
        or lowered.get("ten_benh")
        or ""
    ).strip()
    if not ICD_CODE_RE.fullmatch(code) or not title:
        return None
    return {
        "code": code,
        "title": title,
        "description": str(lowered.get("description") or lowered.get("definition") or "").strip(),
        "synonyms": _string_list(lowered.get("synonyms") or lowered.get("synonym")),
        "inclusions": _string_list(lowered.get("inclusions") or lowered.get("inclusion")),
        "language": str(lowered.get("language") or lowered.get("lang") or "und").strip(),
        "parent": str(lowered.get("parent") or "").strip(),
        "class_kind": str(lowered.get("class_kind") or lowered.get("classkind") or "category").strip(),
        "source": str(lowered.get("source") or source_name).strip(),
    }


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            yield value


def _iter_delimited(path: Path) -> Iterator[dict[str, Any]]:
    delimiter = "\t" if path.suffix.casefold() == ".tsv" else ","
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle, delimiter=delimiter)


def iter_icd_records(source_dir: str | Path) -> Iterator[dict[str, Any]]:
    root = Path(source_dir)
    paths = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.casefold() in {".jsonl", ".csv", ".tsv"}
        ),
        key=lambda path: ("supplemental" in path.name.casefold(), str(path)),
    )
    if not paths:
        raise FileNotFoundError(f"no ICD JSONL/CSV/TSV source found under {root}")

    for path in paths:
        source_name = str(path.relative_to(root)).replace("\\", "/")
        rows = _iter_jsonl(path) if path.suffix.casefold() == ".jsonl" else _iter_delimited(path)
        for raw in rows:
            record = _canonical_icd_record(raw, source_name)
            if record is not None:
                yield record


def build_icd_index(source_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    files = _source_files(source_root, {".jsonl", ".csv", ".tsv", ".json"})
    metadata = {
        "schema_version": 1,
        "vocabulary": "ICD10",
        "builder": "clinical_concepts.knowledge_base.builders.build_icd_index",
        "source_files": files,
    }
    writer = KnowledgeBaseWriter(output_root / "index.sqlite3", metadata)
    try:
        processed = 0
        for record in iter_icd_records(source_root):
            concept = ConceptInput(
                vocabulary="ICD10",
                code=record["code"],
                preferred_name=record["title"],
                language=record["language"],
                concept_type=record["class_kind"],
                source=record["source"],
                preference_rank=0,
                details={
                    "description": record["description"],
                    "parent": record["parent"],
                },
            )
            concept_id = writer.add_concept(concept)
            writer.add_alias(
                concept_id,
                record["title"],
                language=record["language"],
                term_type="title",
                source=record["source"],
                is_preferred=True,
            )
            for alias in record["synonyms"]:
                writer.add_alias(
                    concept_id,
                    alias,
                    language=record["language"],
                    term_type="synonym",
                    source=record["source"],
                )
            for alias in record["inclusions"]:
                writer.add_alias(
                    concept_id,
                    alias,
                    language=record["language"],
                    term_type="inclusion",
                    source=record["source"],
                )
            processed += 1
            if processed % 5000 == 0:
                writer.commit_batch()
        counts = writer.finish()
    except Exception:
        writer.close()
        raise

    result = {
        **metadata,
        **counts,
        "processed_rows": processed,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_build_manifest(output_root, result)
    return result


@contextmanager
def _open_rxnconso(source_dir: Path) -> Iterator[tuple[TextIO, str]]:
    rrf_paths = sorted(source_dir.rglob("RXNCONSO.RRF"))
    if rrf_paths:
        with rrf_paths[0].open("r", encoding="utf-8-sig", newline="") as handle:
            yield handle, str(rrf_paths[0].relative_to(source_dir)).replace("\\", "/")
        return

    zip_paths = sorted(source_dir.rglob("*.zip"))
    for zip_path in zip_paths:
        archive = zipfile.ZipFile(zip_path)
        members = [name for name in archive.namelist() if name.upper().endswith("RXNCONSO.RRF")]
        if not members:
            archive.close()
            continue
        raw = archive.open(members[0], "r")
        text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        try:
            source_name = f"{zip_path.relative_to(source_dir).as_posix()}!/{members[0]}"
            yield text, source_name
        finally:
            text.close()
            archive.close()
        return
    raise FileNotFoundError(f"RXNCONSO.RRF or a containing ZIP was not found under {source_dir}")


def _rxnorm_preference_rank(sab: str, tty: str, is_preferred: bool) -> int:
    source_rank = 0 if sab == "RXNORM" else 100
    preferred_rank = 0 if is_preferred else 30
    return source_rank + preferred_rank + RXNORM_TTY_RANK.get(tty, 20)


def build_rxnorm_index(source_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source_root = Path(source_dir)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    files = _source_files(source_root, {".zip", ".rrf", ".json"})
    term_synonyms = _load_rxnorm_term_synonyms(source_root)
    metadata = {
        "schema_version": 1,
        "vocabulary": "RXNORM",
        "builder": "clinical_concepts.knowledge_base.builders.build_rxnorm_index",
        "source_files": files,
        "term_synonyms": term_synonyms,
    }
    writer = KnowledgeBaseWriter(output_root / "index.sqlite3", metadata)
    processed = 0
    skipped = 0
    try:
        with _open_rxnconso(source_root) as (handle, source_name):
            for line_number, line in enumerate(handle, start=1):
                fields = line.rstrip("\r\n").split("|")
                if fields and fields[-1] == "":
                    fields.pop()
                if len(fields) < RXNCONSO_FIELDS:
                    raise ValueError(
                        f"{source_name}:{line_number}: expected {RXNCONSO_FIELDS} fields, got {len(fields)}"
                    )
                rxcui, language = fields[0], fields[1]
                is_preferred = fields[6] == "Y"
                sab, tty, name, suppress = fields[11], fields[12], fields[14], fields[16]
                if language != "ENG" or suppress != "N" or not RXCUI_RE.fullmatch(rxcui) or not name.strip():
                    skipped += 1
                    continue
                rank = _rxnorm_preference_rank(sab, tty, is_preferred)
                concept_id = writer.add_concept(
                    ConceptInput(
                        vocabulary="RXNORM",
                        code=rxcui,
                        preferred_name=name.strip(),
                        language="en",
                        concept_type=tty,
                        source=source_name,
                        preference_rank=rank,
                        details={"sab": sab, "tty": tty},
                    )
                )
                writer.add_alias(
                    concept_id,
                    name,
                    language="en",
                    term_type=tty,
                    source=sab,
                    is_preferred=is_preferred and sab == "RXNORM",
                )
                processed += 1
                if processed % 25000 == 0:
                    writer.commit_batch()
        counts = writer.finish()
    except Exception:
        writer.close()
        raise

    result = {
        **metadata,
        **counts,
        "processed_rows": processed,
        "skipped_rows": skipped,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_build_manifest(output_root, result)
    return result
