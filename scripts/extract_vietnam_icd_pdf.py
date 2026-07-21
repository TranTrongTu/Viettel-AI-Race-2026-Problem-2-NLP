"""Extract the official Vietnamese ICD-10 appendix into reviewed JSONL rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ICD_CODE_RE = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")
SPACE_RE = re.compile(r"\s+")
CODE_DECORATION_RE = re.compile(r"[^A-Z0-9.]")
CODE_COLUMN = (850.0, 885.0)
COMPACT_CODE_COLUMN = (885.0, 922.0)
ENGLISH_TITLE_COLUMN = (922.0, 994.0)
ENGLISH_GUIDANCE_COLUMN = (994.0, 1072.0)
VIETNAMESE_TITLE_COLUMN = (1072.0, 1166.0)
VIETNAMESE_GUIDANCE_COLUMN = (1166.0, 1258.0)


@dataclass(frozen=True, slots=True)
class TextFragment:
    x: float
    y: float
    text: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean(value: str) -> str:
    return SPACE_RE.sub(" ", value).strip()


def _code(value: str) -> str:
    return CODE_DECORATION_RE.sub("", _clean(value).upper().replace("/", "."))


def _column_text(fragments: list[TextFragment], bounds: tuple[float, float]) -> str:
    lower, upper = bounds
    selected = sorted(
        (fragment for fragment in fragments if lower <= fragment.x < upper and _clean(fragment.text)),
        key=lambda fragment: (-fragment.y, fragment.x),
    )
    return _clean(" ".join(_clean(fragment.text) for fragment in selected))


def extract_page_records(fragments: list[TextFragment], page_number: int) -> list[dict[str, Any]]:
    anchors = sorted(
        (
            fragment
            for fragment in fragments
            if CODE_COLUMN[0] <= fragment.x < CODE_COLUMN[1]
            and ICD_CODE_RE.fullmatch(_code(fragment.text))
        ),
        key=lambda fragment: -fragment.y,
    )
    records: list[dict[str, Any]] = []
    for index, anchor in enumerate(anchors):
        top = anchor.y + 1.5
        bottom = anchors[index + 1].y + 1.5 if index + 1 < len(anchors) else float("-inf")
        row = [fragment for fragment in fragments if bottom < fragment.y <= top]
        code = _code(anchor.text)
        compact_code = _code(_column_text(row, COMPACT_CODE_COLUMN))
        title_en = _column_text(row, ENGLISH_TITLE_COLUMN)
        guidance_en = _column_text(row, ENGLISH_GUIDANCE_COLUMN)
        title_vi = _column_text(row, VIETNAMESE_TITLE_COLUMN)
        guidance_vi = _column_text(row, VIETNAMESE_GUIDANCE_COLUMN)

        records.append(
            {
                "code": code,
                "compact_code": compact_code,
                "title": title_vi or title_en,
                "english_title": title_en,
                "description": _clean(" ".join(item for item in (guidance_vi, guidance_en) if item)),
                "synonyms": [title_en] if title_en and title_en.casefold() != title_vi.casefold() else [],
                "inclusions": [],
                "language": "vi" if title_vi else "en",
                "class_kind": "category",
                "source": "Vietnam MOH Circular 06/2026/TT-BYT appendix",
                "source_page": page_number,
            }
        )
    return records


def extract_pdf(pdf_path: Path, output_dir: Path) -> dict[str, Any]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("install build dependencies with: pip install -r requirements-kb.txt") from exc

    logging.getLogger("pypdf").setLevel(logging.ERROR)
    reader = PdfReader(pdf_path)
    records: list[dict[str, Any]] = []

    for page_number, page in enumerate(reader.pages, start=1):
        fragments: list[TextFragment] = []

        def collect(text: str, _cm: Any, tm: Any, _font: Any, _font_size: Any) -> None:
            if text and len(tm) >= 6:
                fragments.append(TextFragment(float(tm[4]), float(tm[5]), text))

        page.extract_text(visitor_text=collect)
        records.extend(extract_page_records(fragments, page_number))
        if page_number % 100 == 0:
            print(f"Extracted {page_number}/{len(reader.pages)} pages, {len(records)} rows", flush=True)

    issues: list[str] = []
    valid_records: list[dict[str, Any]] = []
    seen_codes: set[str] = set()
    for record in records:
        code = record["code"]
        compact = record["compact_code"]
        if compact != code.replace(".", ""):
            issues.append(f"page {record['source_page']}: compact code mismatch for {code}: {compact!r}")
            continue
        if not record["title"]:
            issues.append(f"page {record['source_page']}: missing title for {code}")
            continue
        if code in seen_codes:
            issues.append(f"page {record['source_page']}: duplicate code {code}")
            continue
        seen_codes.add(code)
        record.pop("compact_code")
        valid_records.append(record)

    vietnamese_count = sum(record["language"] == "vi" for record in valid_records)
    if len(valid_records) < 10_000:
        issues.append(f"only {len(valid_records)} valid codes were extracted; expected at least 10000")
    if valid_records and vietnamese_count / len(valid_records) < 0.95:
        issues.append(
            f"only {vietnamese_count}/{len(valid_records)} records have Vietnamese titles; expected >= 95%"
        )
    if issues:
        preview = "\n".join(issues[:20])
        raise ValueError(f"ICD PDF extraction failed validation with {len(issues)} issue(s):\n{preview}")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "vietnam_icd10_2026_vi.jsonl"
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for record in valid_records:
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "source_id": "moh-vietnam-icd10-circular-06-2026-extract",
        "authority": "Ministry of Health of Vietnam via Government Portal",
        "release": "06/2026/TT-BYT; effective 2026-07-01",
        "source_artifact": str(pdf_path).replace("\\", "/"),
        "source_sha256": _sha256(pdf_path),
        "artifact": output_path.name,
        "artifact_sha256": _sha256(output_path),
        "page_count": len(reader.pages),
        "record_count": len(valid_records),
        "vietnamese_title_count": vietnamese_count,
        "extractor": "scripts/extract_vietnam_icd_pdf.py coordinate schema v1",
        "extracted_at": datetime.now(timezone.utc).isoformat(),
        "usage": "external_permitted_knowledge_only; never derived from public test",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pdf",
        default="data/external/icd10/vietnam-2026/06-byt-kem.pdf",
    )
    parser.add_argument(
        "--output-dir",
        default="data/external/icd10/vietnam-2026-extracted",
    )
    args = parser.parse_args()
    result = extract_pdf(Path(args.pdf), Path(args.output_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
