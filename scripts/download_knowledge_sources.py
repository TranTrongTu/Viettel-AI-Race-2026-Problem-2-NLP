"""Download pinned, redistributable terminology source artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


@dataclass(frozen=True, slots=True)
class SourceSpec:
    source_id: str
    authority: str
    release: str
    url: str
    filename: str
    relative_dir: str
    license_note: str
    expected_md5: str | None = None


SOURCES = {
    "rxnorm": SourceSpec(
        source_id="nlm-rxnorm-current-prescribable-content",
        authority="U.S. National Library of Medicine",
        release="2026-07-06",
        url="https://download.nlm.nih.gov/rxnorm/RxNorm_full_prescribe_07062026.zip",
        filename="RxNorm_full_prescribe_07062026.zip",
        relative_dir="rxnorm/2026-07-06-prescribable",
        license_note="NLM Current Prescribable Content; no license required; public domain subset.",
        expected_md5="767678e3b5b1d6fe358b61c21659f3ef",
    ),
    "vietnam_icd": SourceSpec(
        source_id="moh-vietnam-icd10-circular-06-2026",
        authority="Ministry of Health of Vietnam via Government Portal",
        release="06/2026/TT-BYT; effective 2026-07-01",
        url="https://datafiles.chinhphu.vn/cpp/files/vbpq/2026/4/06-byt-kem.pdf",
        filename="06-byt-kem.pdf",
        relative_dir="icd10/vietnam-2026",
        license_note="Official legal-document attachment; retain source attribution and verify reuse terms.",
    ),
}


def _hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec: SourceSpec, output_root: Path, *, force: bool = False) -> dict[str, object]:
    target_dir = output_root / spec.relative_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / spec.filename

    if target.exists() and not force:
        if spec.expected_md5 and _hash(target, "md5") != spec.expected_md5:
            raise ValueError(f"existing artifact has the wrong MD5: {target}")
    else:
        partial = target.with_suffix(target.suffix + ".part")
        request = urllib.request.Request(spec.url, headers={"User-Agent": "clinical-concepts-kb/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if spec.expected_md5 and _hash(partial, "md5") != spec.expected_md5:
                raise ValueError(f"downloaded artifact has the wrong MD5: {partial}")
            os.replace(partial, target)
        finally:
            if partial.exists():
                partial.unlink()

    manifest = {
        "source_id": spec.source_id,
        "authority": spec.authority,
        "release": spec.release,
        "source_url": spec.url,
        "artifact": spec.filename,
        "size": target.stat().st_size,
        "md5": _hash(target, "md5"),
        "sha256": _hash(target, "sha256"),
        "expected_md5": spec.expected_md5,
        "license_note": spec.license_note,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "usage": "external_permitted_knowledge_only; never derived from public test",
    }
    (target_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["all", *SOURCES], default="all")
    parser.add_argument("--output-root", default="data/external")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    names = list(SOURCES) if args.source == "all" else [args.source]
    for name in names:
        result = download(SOURCES[name], Path(args.output_root), force=args.force)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
