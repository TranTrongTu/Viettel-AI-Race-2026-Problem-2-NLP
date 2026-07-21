"""Export WHO ICD-10 2019 API entities to reproducible JSONL source data."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ROOT_URL = "https://id.who.int/icd/release/10/2019"
ICD_CODE_RE = re.compile(r"^[A-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?$")


def _token(client_id: str, client_secret: str) -> str:
    body = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": "icdapi_access"}).encode()
    password_manager = urllib.request.HTTPPasswordMgrWithDefaultRealm()
    password_manager.add_password(None, TOKEN_URL, client_id, client_secret)
    opener = urllib.request.build_opener(urllib.request.HTTPBasicAuthHandler(password_manager))
    request = urllib.request.Request(TOKEN_URL, data=body, method="POST")
    with opener.open(request, timeout=60) as response:
        payload = json.load(response)
    return str(payload["access_token"])


def _fetch(url: str, access_token: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url.replace("http://", "https://", 1),
        headers={
            "Accept": "application/json",
            "Accept-Language": "en",
            "API-Version": "v2",
            "Authorization": f"Bearer {access_token}",
            "User-Agent": "clinical-concepts-kb/1.0",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        value = json.load(response)
    if not isinstance(value, dict):
        raise ValueError(f"unexpected WHO API response from {url}")
    return value


def _property(payload: dict[str, Any], *names: str) -> Any:
    wanted = {name.casefold() for name in names}
    for key, value in payload.items():
        tail = key.rsplit("/", 1)[-1].rsplit("#", 1)[-1].casefold()
        if key.casefold() in wanted or tail in wanted:
            return value
    return None


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return str(value.get("@value") or value.get("label") or "").strip()
    return ""


def _texts(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    result: list[str] = []
    for item in values:
        text = _text(item)
        if text and text not in result:
            result.append(text)
    return result


def _uris(value: Any) -> list[str]:
    values = value if isinstance(value, list) else [value]
    result: list[str] = []
    for item in values:
        uri = item if isinstance(item, str) else item.get("@id") if isinstance(item, dict) else None
        if isinstance(uri, str) and uri:
            result.append(uri)
    return result


def export_icd10(client_id: str, client_secret: str, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "who_icd10_2019_en.jsonl"
    access_token = _token(client_id, client_secret)
    pending = deque([ROOT_URL])
    visited: set[str] = set()
    record_count = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        while pending:
            uri = pending.popleft()
            canonical_uri = uri.replace("https://", "http://", 1)
            if canonical_uri in visited:
                continue
            visited.add(canonical_uri)
            try:
                payload = _fetch(uri, access_token)
            except urllib.error.HTTPError as exc:
                if exc.code != 401:
                    raise
                access_token = _token(client_id, client_secret)
                payload = _fetch(uri, access_token)

            pending.extend(_uris(_property(payload, "child", "narrowerTransitive")))
            code = _text(_property(payload, "code")).upper()
            title = _text(_property(payload, "title", "prefLabel"))
            if not ICD_CODE_RE.fullmatch(code) or not title:
                continue
            parents = _uris(_property(payload, "parent", "broaderTransitive"))
            record = {
                "code": code,
                "title": title,
                "description": _text(_property(payload, "definition", "longDefinition")),
                "synonyms": _texts(_property(payload, "synonym", "altLabel")),
                "inclusions": _texts(_property(payload, "inclusion")),
                "exclusions": _texts(_property(payload, "exclusion")),
                "language": "en",
                "parent": parents[0].rsplit("/", 1)[-1] if parents else "",
                "class_kind": _text(_property(payload, "classKind")) or "category",
                "source": "WHO ICD-10 2019 API",
                "source_uri": _text(payload.get("@id")) or canonical_uri,
            }
            output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            record_count += 1

    manifest = {
        "source_id": "who-icd10-2019-en-api",
        "authority": "World Health Organization",
        "release": "2019",
        "language": "en",
        "source_url": ROOT_URL,
        "artifact": output_path.name,
        "record_count": record_count,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "license_note": "WHO ICD-10 2019, CC BY-ND 3.0 IGO; do not adapt or translate without permission.",
        "usage": "external_permitted_knowledge_only; never derived from public test",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-id", default=os.environ.get("WHO_ICD_CLIENT_ID"))
    parser.add_argument("--client-secret", default=os.environ.get("WHO_ICD_CLIENT_SECRET"))
    parser.add_argument("--output-dir", default="data/external/icd10/who-2019-en")
    args = parser.parse_args()
    if not args.client_id or not args.client_secret:
        parser.error("set WHO_ICD_CLIENT_ID and WHO_ICD_CLIENT_SECRET or pass both credential flags")
    result = export_icd10(args.client_id, args.client_secret, Path(args.output_dir))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
