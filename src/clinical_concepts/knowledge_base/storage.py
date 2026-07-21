"""SQLite schema and streaming writer for local terminology indexes."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from clinical_concepts.knowledge_base.text import normalize_term


SCHEMA = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA temp_store = MEMORY;

CREATE TABLE metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE concepts (
    id INTEGER PRIMARY KEY,
    vocabulary TEXT NOT NULL,
    code TEXT NOT NULL,
    preferred_name TEXT NOT NULL,
    language TEXT NOT NULL,
    concept_type TEXT NOT NULL,
    source TEXT NOT NULL,
    preference_rank INTEGER NOT NULL DEFAULT 9999,
    details_json TEXT NOT NULL DEFAULT '{}',
    UNIQUE(vocabulary, code)
);

CREATE TABLE aliases (
    id INTEGER PRIMARY KEY,
    concept_id INTEGER NOT NULL REFERENCES concepts(id),
    alias TEXT NOT NULL,
    normalized_alias TEXT NOT NULL,
    language TEXT NOT NULL,
    term_type TEXT NOT NULL,
    source TEXT NOT NULL,
    is_preferred INTEGER NOT NULL DEFAULT 0,
    UNIQUE(concept_id, normalized_alias)
);

CREATE INDEX aliases_exact_idx ON aliases(normalized_alias);
CREATE INDEX aliases_concept_idx ON aliases(concept_id);

CREATE VIRTUAL TABLE aliases_fts USING fts5(
    normalized_alias,
    concept_id UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


@dataclass(frozen=True, slots=True)
class ConceptInput:
    vocabulary: str
    code: str
    preferred_name: str
    language: str
    concept_type: str
    source: str
    preference_rank: int = 9999
    details: dict[str, Any] | None = None


class KnowledgeBaseWriter:
    """Incrementally build one terminology index without retaining it in RAM."""

    def __init__(self, path: str | Path, metadata: dict[str, Any]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            self.path.unlink()
        self.connection = sqlite3.connect(self.path)
        self.connection.executescript(SCHEMA)
        self.connection.executemany(
            "INSERT INTO metadata(key, value) VALUES (?, ?)",
            ((key, json.dumps(value, ensure_ascii=False, sort_keys=True)) for key, value in metadata.items()),
        )
        self.concept_count = 0
        self.alias_count = 0

    def add_concept(self, concept: ConceptInput) -> int:
        details_json = json.dumps(concept.details or {}, ensure_ascii=False, sort_keys=True)
        self.connection.execute(
            """
            INSERT INTO concepts(
                vocabulary, code, preferred_name, language, concept_type,
                source, preference_rank, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(vocabulary, code) DO UPDATE SET
                preferred_name = CASE
                    WHEN excluded.preference_rank < concepts.preference_rank
                    THEN excluded.preferred_name ELSE concepts.preferred_name END,
                language = CASE
                    WHEN excluded.preference_rank < concepts.preference_rank
                    THEN excluded.language ELSE concepts.language END,
                concept_type = CASE
                    WHEN excluded.preference_rank < concepts.preference_rank
                    THEN excluded.concept_type ELSE concepts.concept_type END,
                preference_rank = MIN(concepts.preference_rank, excluded.preference_rank)
            """,
            (
                concept.vocabulary,
                concept.code,
                concept.preferred_name,
                concept.language,
                concept.concept_type,
                concept.source,
                concept.preference_rank,
                details_json,
            ),
        )
        row = self.connection.execute(
            "SELECT id FROM concepts WHERE vocabulary = ? AND code = ?",
            (concept.vocabulary, concept.code),
        ).fetchone()
        if row is None:
            raise RuntimeError(f"failed to insert concept {concept.vocabulary}:{concept.code}")
        return int(row[0])

    def add_alias(
        self,
        concept_id: int,
        alias: str,
        *,
        language: str,
        term_type: str,
        source: str,
        is_preferred: bool = False,
    ) -> bool:
        normalized = normalize_term(alias)
        if not normalized:
            return False
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO aliases(
                concept_id, alias, normalized_alias, language, term_type, source, is_preferred
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (concept_id, alias.strip(), normalized, language, term_type, source, int(is_preferred)),
        )
        if cursor.rowcount != 1:
            return False
        alias_id = int(cursor.lastrowid)
        self.connection.execute(
            "INSERT INTO aliases_fts(rowid, normalized_alias, concept_id) VALUES (?, ?, ?)",
            (alias_id, normalized, concept_id),
        )
        self.alias_count += 1
        return True

    def commit_batch(self) -> None:
        self.connection.commit()

    def finish(self) -> dict[str, int]:
        self.connection.commit()
        self.connection.execute("PRAGMA optimize")
        self.connection.commit()
        self.concept_count = int(self.connection.execute("SELECT COUNT(*) FROM concepts").fetchone()[0])
        self.alias_count = int(self.connection.execute("SELECT COUNT(*) FROM aliases").fetchone()[0])
        self.connection.close()
        return {"concept_count": self.concept_count, "alias_count": self.alias_count}

    def close(self) -> None:
        self.connection.close()
