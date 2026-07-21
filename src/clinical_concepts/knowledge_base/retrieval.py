"""Exact and BM25 lexical retrieval over a frozen terminology index."""

from __future__ import annotations

import json
import re
import sqlite3
from decimal import Decimal, InvalidOperation
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from clinical_concepts.knowledge_base.text import normalize_term


CONCENTRATION_RE = re.compile(
    r"(?P<value>\d+(?:[.,]\d+)?)\s*(?P<numerator>mcg|ug|µg|μg|mg)\s*/\s*(?P<denominator>mg|g|ml)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class CandidateMatch:
    code: str
    preferred_name: str
    matched_alias: str
    concept_type: str
    score: float
    match_type: str


class KnowledgeBaseIndex:
    """Read-only handle to one generated SQLite terminology index."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"knowledge-base index not found: {self.path}")
        uri = f"{self.path.resolve().as_uri()}?mode=ro"
        self.connection = sqlite3.connect(uri, uri=True)
        self.connection.row_factory = sqlite3.Row
        self.metadata = {
            row["key"]: json.loads(row["value"])
            for row in self.connection.execute("SELECT key, value FROM metadata")
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "KnowledgeBaseIndex":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _similarity(query: str, alias: str) -> float:
        query_tokens = set(query.split())
        alias_tokens = set(alias.split())
        if not query_tokens or not alias_tokens:
            return 0.0
        query_numbers = {token for token in query_tokens if token[0].isdigit()}
        alias_numbers = {token for token in alias_tokens if token[0].isdigit()}
        if query_numbers and alias_numbers and not alias_numbers.issubset(query_numbers):
            return 0.0
        overlap = len(query_tokens & alias_tokens)
        coverage = overlap / len(alias_tokens)
        precision = overlap / len(query_tokens)
        sequence = SequenceMatcher(None, query, alias).ratio()
        contains_bonus = 0.08 if alias in query or query in alias else 0.0
        return min(0.99, 0.4 * coverage + 0.45 * precision + 0.15 * sequence + contains_bonus)

    @staticmethod
    def _fts_query(normalized: str) -> str:
        tokens = list(dict.fromkeys(normalized.split()))
        return " OR ".join(f'"{token}"' for token in tokens)

    def _expand_query(self, normalized: str) -> str:
        if self.metadata.get("vocabulary") != "RXNORM":
            return normalized
        expansions = {
            "po": "oral",
            "uong": "oral",
            "iv": "intravenous",
            "tm": "intravenous",
            "im": "intramuscular",
            "tb": "intramuscular",
            "sc": "subcutaneous",
            "td": "transdermal",
        }
        tokens = normalized.split()
        expanded = [*tokens, *(expansions[token] for token in tokens if token in expansions)]
        return " ".join(dict.fromkeys(expanded))

    def _apply_term_synonyms(self, normalized: str) -> str:
        synonyms = self.metadata.get("term_synonyms", {})
        if not isinstance(synonyms, dict):
            return normalized
        result = normalized
        for alias, canonical in sorted(
            synonyms.items(), key=lambda item: -len(str(item[0]))
        ):
            alias_normalized = normalize_term(str(alias))
            canonical_normalized = normalize_term(str(canonical))
            if not alias_normalized or not canonical_normalized:
                continue
            result = re.sub(
                rf"(?<![a-z0-9]){re.escape(alias_normalized)}(?![a-z0-9])",
                canonical_normalized,
                result,
            )
        return result

    @staticmethod
    def _canonical_concentration(mention: str) -> str | None:
        match = CONCENTRATION_RE.search(mention)
        if match is None:
            return None
        try:
            value = Decimal(match.group("value").replace(",", "."))
        except InvalidOperation:
            return None

        numerator = match.group("numerator").casefold()
        denominator = match.group("denominator").casefold()
        numerator_mg = (
            value / Decimal(1000)
            if numerator in {"mcg", "ug", "µg", "μg"}
            else value
        )
        if denominator == "g":
            canonical_value = numerator_mg / Decimal(1000)
            canonical_unit = "MG/MG"
        elif denominator == "mg":
            canonical_value = numerator_mg
            canonical_unit = "MG/MG"
        else:
            canonical_value = numerator_mg
            canonical_unit = "MG/ML"
        number = format(canonical_value.normalize(), "f")
        replacement = f"{number} {canonical_unit}"
        return mention[: match.start()] + replacement + mention[match.end() :]

    def _query_variants(self, mention: str) -> list[str]:
        normalized = normalize_term(mention)
        variants = [normalized]
        if self.metadata.get("vocabulary") == "RXNORM":
            variants.append(self._apply_term_synonyms(normalized))
            concentration = self._canonical_concentration(mention)
            if concentration is not None:
                normalized_concentration = normalize_term(concentration)
                variants.extend(
                    [
                        normalized_concentration,
                        self._apply_term_synonyms(normalized_concentration),
                    ]
                )
        return list(dict.fromkeys(variant for variant in variants if variant))

    def child_codes(self, parent_code: str) -> list[str]:
        """Return ICD subcategory codes in deterministic order."""

        if self.metadata.get("vocabulary") != "ICD10" or "." in parent_code:
            return []
        rows = self.connection.execute(
            "SELECT code FROM concepts WHERE code GLOB ? ORDER BY code",
            (f"{parent_code}.*",),
        ).fetchall()
        return [str(row["code"]) for row in rows]

    def _structured_bonus(self, query: str, alias: str, concept_type: str) -> float:
        if self.metadata.get("vocabulary") != "RXNORM":
            return 0.0
        route_terms = {"oral", "intravenous", "intramuscular", "subcutaneous", "transdermal"}
        query_routes = set(query.split()) & route_terms
        if not query_routes:
            return 0.0
        bonus = 0.08 if set(alias.split()) & query_routes else 0.0
        if concept_type in {"SCD", "SBD", "GPCK", "BPCK"}:
            bonus += 0.08
        elif concept_type in {"SCDC", "SBDC"}:
            bonus -= 0.04
        return bonus

    def _lexical_matches(
        self,
        mention: str,
        *,
        limit: int,
        min_score: float,
        pool_size: int,
        excluded_codes: frozenset[str] = frozenset(),
        match_type: str = "bm25_lexical",
    ) -> list[CandidateMatch]:
        variants = self._query_variants(mention)
        if not variants or limit < 1:
            return []
        normalized = variants[-1]
        search_normalized = self._expand_query(normalized)
        rows = self.connection.execute(
            """
            SELECT c.code, c.preferred_name, c.concept_type, a.alias, a.normalized_alias,
                   bm25(aliases_fts) AS bm25_score
            FROM aliases_fts
            JOIN aliases a ON a.id = aliases_fts.rowid
            JOIN concepts c ON c.id = a.concept_id
            WHERE aliases_fts MATCH ?
            ORDER BY bm25_score, a.is_preferred DESC
            LIMIT ?
            """,
            (self._fts_query(search_normalized), pool_size),
        ).fetchall()

        best_by_code: dict[str, CandidateMatch] = {}
        for row in rows:
            code = str(row["code"])
            if code in excluded_codes:
                continue
            score = self._similarity(search_normalized, row["normalized_alias"])
            score = max(
                0.0,
                min(
                    0.99,
                    score
                    + self._structured_bonus(
                        search_normalized,
                        row["normalized_alias"],
                        row["concept_type"],
                    ),
                ),
            )
            match = CandidateMatch(
                code=code,
                preferred_name=row["preferred_name"],
                matched_alias=row["alias"],
                concept_type=row["concept_type"],
                score=score,
                match_type=match_type,
            )
            previous = best_by_code.get(match.code)
            if previous is None or match.score > previous.score:
                best_by_code[match.code] = match

        ranked = sorted(
            (match for match in best_by_code.values() if match.score >= min_score),
            key=lambda match: (-match.score, match.code),
        )
        return ranked[:limit]

    def mine_hard_negatives(
        self,
        mention: str,
        positive_codes: set[str] | frozenset[str],
        *,
        limit: int = 3,
        min_score: float = 0.05,
    ) -> list[CandidateMatch]:
        """Retrieve confusable lexical candidates while excluding known positives."""

        if not positive_codes:
            raise ValueError("positive_codes must not be empty when mining negatives")
        return self._lexical_matches(
            mention,
            limit=limit,
            min_score=min_score,
            pool_size=max(200, limit * 100),
            excluded_codes=frozenset(positive_codes),
            match_type="bm25_hard_negative",
        )

    def retrieve(self, mention: str, *, limit: int = 3, min_score: float = 0.45) -> list[CandidateMatch]:
        variants = self._query_variants(mention)
        if not variants or limit < 1:
            return []

        exact_matches: dict[str, CandidateMatch] = {}
        for variant in variants:
            exact_rows = self.connection.execute(
                """
                SELECT c.code, c.preferred_name, c.concept_type, a.alias
                FROM aliases a
                JOIN concepts c ON c.id = a.concept_id
                WHERE a.normalized_alias = ?
                ORDER BY a.is_preferred DESC, c.preference_rank, c.code
                LIMIT ?
                """,
                (variant, limit),
            ).fetchall()
            for row in exact_rows:
                exact_matches.setdefault(
                    str(row["code"]),
                    CandidateMatch(
                        code=row["code"],
                        preferred_name=row["preferred_name"],
                        matched_alias=row["alias"],
                        concept_type=row["concept_type"],
                        score=1.0,
                        match_type="exact",
                    ),
                )
        if exact_matches:
            return list(exact_matches.values())[:limit]

        return self._lexical_matches(
            mention,
            limit=limit,
            min_score=min_score,
            pool_size=max(50, limit * 25),
        )
