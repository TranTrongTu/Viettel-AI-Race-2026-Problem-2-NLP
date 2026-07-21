"""Download and checksum the frozen Phase 3 encoder for offline use."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from clinical_concepts.io import write_json


DEFAULT_REPO = "distilbert/distilbert-base-multilingual-cased"
ALLOW_PATTERNS = (
    "README.md",
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(
    repo_id: str,
    output_dir: str | Path,
    *,
    revision: str = "main",
) -> dict[str, object]:
    from huggingface_hub import HfApi, snapshot_download

    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"refusing to replace non-empty model directory: {target}")
    info = HfApi().model_info(repo_id, revision=revision, files_metadata=True)
    resolved_revision = info.sha
    snapshot_download(
        repo_id=repo_id,
        revision=resolved_revision,
        local_dir=target,
        allow_patterns=list(ALLOW_PATTERNS),
    )
    files = sorted(path for path in target.rglob("*") if path.is_file())
    required = {"config.json", "model.safetensors", "tokenizer.json", "vocab.txt"}
    missing = sorted(required - {path.name for path in files})
    if missing:
        raise FileNotFoundError(f"downloaded snapshot is missing required files: {missing}")

    manifest = {
        "manifest_version": 1,
        "model_role": "phase3_ner_base_encoder",
        "repo_id": repo_id,
        "requested_revision": revision,
        "resolved_revision": resolved_revision,
        "source_url": f"https://huggingface.co/{repo_id}",
        "license": "apache-2.0",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "allow_patterns": list(ALLOW_PATTERNS),
        "files": [
            {
                "path": path.relative_to(target).as_posix(),
                "size": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
            if ".cache" not in path.parts
        ],
    }
    write_json(target / "download_manifest.json", manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO)
    parser.add_argument("--revision", default="main")
    parser.add_argument(
        "--output-dir",
        default="models/base/distilbert-base-multilingual-cased",
    )
    args = parser.parse_args()
    try:
        manifest = download_model(
            args.repo_id,
            args.output_dir,
            revision=args.revision,
        )
    except Exception as exc:
        print(f"Phase 3 model download failed: {exc}", file=sys.stderr)
        return 1
    print(f"repo_id={json.dumps(manifest['repo_id'])}")
    print(f"resolved_revision={json.dumps(manifest['resolved_revision'])}")
    print(f"file_count={len(manifest['files'])}")
    print(f"manifest={Path(args.output_dir) / 'download_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
