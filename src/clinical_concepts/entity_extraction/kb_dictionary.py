"""High-precision entity spans from frozen ICD-10 and RxNorm aliases."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import DIAGNOSIS, MEDICATION, InternalSpan


RULE_SOURCE = "frozen_icd10_rxnorm_knowledge_bases"
_TERMINAL = "\0"
_RAW_TOKEN_RE = re.compile(r"[^\W_]+(?:[.,][0-9]+)?", flags=re.UNICODE)
_DIAGNOSIS_CUE_RE = re.compile(
    r"(?iu)(?:chẩn\s*đoán|kết\s*luận|đánh\s*giá|tiền\s*sử|"
    r"đã\s*từng|mắc|điều\s*trị|assessment|impression|history\s+of)\s*[:\-]?\s*$"
)
_MEDICATION_SUFFIX_RE = re.compile(
    r"(?ix)^(?P<suffix>"
    r"\s+"
    r"(?:(?:tab(?:let)?s?|caps?(?:ule)?s?|viên|ống|chai|lọ|"
    r"xl|xr|er|sr|cr)\s+){0,2}"
    r"\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*"
    r"(?:mcg|µg|ug|mg|g|ml|iu|unit)s?"
    r"(?:\s*/\s*(?:\d+(?:[.,]\d+)?\s*)?(?:mcg|µg|ug|mg|g|ml|dose)s?)?"
    r"(?:\s+(?:tab(?:let)?s?|caps?(?:ule)?s?|viên|ống|chai|lọ|"
    r"xl|xr|er|sr|cr|po|oral|uống|iv|im|sc|td|"
    r"daily|qd|bid|tid|qid|qhs|qam|prn|once|twice|"
    r"mỗi\s+ngày|hằng\s+ngày|hàng\s+ngày|mỗi\s+sáng|mỗi\s+tối|"
    r"khi\s+cần|ngày\s+\d+\s+lần)){0,6}"
    r")"
)

_RXNORM_CONCEPT_TYPES = frozenset({"IN", "PIN", "MIN", "BN"})
_RXNORM_AMBIGUOUS_SINGLE_TOKENS = frozenset(
    {
        "alcohol",
        "calcium",
        "glucose",
        "iron",
        "oxygen",
        "potassium",
        "sodium",
        "water",
        "zinc",
    }
)
_ICD_AMBIGUOUS_ALIASES = frozenset(
    {
        "benh",
        "benh khac",
        "khac",
        "khong dac hieu",
        "khong xac dinh",
        "roi loan",
    }
)


@dataclass(frozen=True, slots=True)
class _TextToken:
    normalized: str
    start: int
    end: int


class _TokenTrie:
    def __init__(self) -> None:
        self.root: dict[str, dict] = {}
        self.alias_count = 0

    def add(self, tokens: tuple[str, ...]) -> None:
        node = self.root
        for token in tokens:
            node = node.setdefault(token, {})
        if _TERMINAL not in node:
            node[_TERMINAL] = {}
            self.alias_count += 1

    def longest_matches(self, tokens: list[_TextToken]) -> Iterable[tuple[int, int]]:
        for start in range(len(tokens)):
            node = self.root
            longest_end: int | None = None
            for index in range(start, len(tokens)):
                node = node.get(tokens[index].normalized)
                if node is None:
                    break
                if _TERMINAL in node:
                    longest_end = index + 1
            if longest_end is not None:
                yield start, longest_end


def _tokenize_text(text: str) -> list[_TextToken]:
    tokens: list[_TextToken] = []
    for match in _RAW_TOKEN_RE.finditer(text):
        normalized = normalize_term(match.group(0))
        for part in normalized.split():
            tokens.append(_TextToken(part, match.start(), match.end()))
    return tokens


def _is_rxnorm_alias_allowed(normalized: str) -> bool:
    tokens = tuple(normalized.split())
    if not tokens or not any(char.isalpha() for char in normalized):
        return False
    if len(tokens) == 1:
        return len(tokens[0]) >= 4 and tokens[0] not in _RXNORM_AMBIGUOUS_SINGLE_TOKENS
    return len(normalized) >= 5


def _is_icd_alias_allowed(normalized: str) -> bool:
    tokens = tuple(normalized.split())
    if not tokens or normalized in _ICD_AMBIGUOUS_ALIASES:
        return False
    if len(tokens) == 1:
        return len(tokens[0]) >= 7
    return len(normalized) >= 8


def _read_aliases(
    path: str | Path,
    *,
    vocabulary: str,
) -> list[str]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"knowledge-base index not found: {source}")
    uri = f"{source.resolve().as_uri()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        if vocabulary == "RXNORM":
            placeholders = ",".join("?" for _ in _RXNORM_CONCEPT_TYPES)
            rows = connection.execute(
                f"""
                SELECT DISTINCT a.normalized_alias
                FROM aliases a
                JOIN concepts c ON c.id = a.concept_id
                WHERE c.concept_type IN ({placeholders})
                ORDER BY a.normalized_alias
                """,
                tuple(sorted(_RXNORM_CONCEPT_TYPES)),
            )
            return [
                str(row[0])
                for row in rows
                if _is_rxnorm_alias_allowed(str(row[0]))
            ]
        if vocabulary == "ICD10":
            rows = connection.execute(
                """
                SELECT DISTINCT a.normalized_alias
                FROM aliases a
                JOIN concepts c ON c.id = a.concept_id
                WHERE substr(c.code, 1, 1) NOT IN ('R', 'V', 'W', 'X', 'Y', 'Z')
                ORDER BY a.normalized_alias
                """
            )
            return [
                str(row[0])
                for row in rows
                if _is_icd_alias_allowed(str(row[0]))
            ]
        raise ValueError(f"unsupported vocabulary: {vocabulary}")
    finally:
        connection.close()


def _extend_medication_span(text: str, end: int) -> int:
    match = _MEDICATION_SUFFIX_RE.match(text[end : end + 120])
    if match is None:
        return end
    extended = end + match.end("suffix")
    while extended > end and text[extended - 1] in " ,:;":
        extended -= 1
    return extended


def _diagnosis_match_is_allowed(text: str, start: int, end: int, token_count: int) -> bool:
    if token_count > 1:
        return True
    line_start = max(text.rfind("\n", 0, start), text.rfind(".", 0, start)) + 1
    prefix = text[line_start:start]
    if _DIAGNOSIS_CUE_RE.search(prefix[-100:]):
        return True
    line_end = text.find("\n", end)
    if line_end < 0:
        line_end = len(text)
    return not text[line_start:start].strip() and not text[end:line_end].strip(" \t:;,.\r")


class KnowledgeBaseSpanExtractor:
    """Load frozen terminology aliases once and propose exact original spans."""

    def __init__(
        self,
        *,
        icd10_index: str | Path | None = None,
        rxnorm_index: str | Path | None = None,
    ) -> None:
        self.icd10_trie: _TokenTrie | None = None
        self.rxnorm_trie: _TokenTrie | None = None
        if icd10_index is not None:
            self.icd10_trie = _TokenTrie()
            for alias in _read_aliases(icd10_index, vocabulary="ICD10"):
                self.icd10_trie.add(tuple(alias.split()))
        if rxnorm_index is not None:
            self.rxnorm_trie = _TokenTrie()
            for alias in _read_aliases(rxnorm_index, vocabulary="RXNORM"):
                self.rxnorm_trie.add(tuple(alias.split()))

    def extract(self, text: str) -> list[InternalSpan]:
        tokens = _tokenize_text(text)
        spans: list[InternalSpan] = []
        if self.rxnorm_trie is not None:
            for token_start, token_end in self.rxnorm_trie.longest_matches(tokens):
                start = tokens[token_start].start
                end = _extend_medication_span(text, tokens[token_end - 1].end)
                spans.append(
                    InternalSpan(
                        start=start,
                        end=end,
                        text=text[start:end],
                        type=MEDICATION,
                        source="rxnorm_alias_dictionary",
                        confidence=0.96,
                        metadata={"rule_source": RULE_SOURCE},
                    )
                )
        if self.icd10_trie is not None:
            for token_start, token_end in self.icd10_trie.longest_matches(tokens):
                start = tokens[token_start].start
                end = tokens[token_end - 1].end
                if not _diagnosis_match_is_allowed(
                    text, start, end, token_end - token_start
                ):
                    continue
                spans.append(
                    InternalSpan(
                        start=start,
                        end=end,
                        text=text[start:end],
                        type=DIAGNOSIS,
                        source="icd10_alias_dictionary",
                        confidence=0.82,
                        metadata={"rule_source": RULE_SOURCE},
                    )
                )
        return spans

    def statistics(self) -> dict[str, int]:
        return {
            "icd10_aliases": self.icd10_trie.alias_count if self.icd10_trie else 0,
            "rxnorm_aliases": self.rxnorm_trie.alias_count if self.rxnorm_trie else 0,
        }


def rule_provenance() -> list[dict[str, object]]:
    return [
        {
            "name": "rxnorm_alias_dictionary",
            "source": RULE_SOURCE,
            "applies_to": [MEDICATION],
        },
        {
            "name": "icd10_alias_dictionary",
            "source": RULE_SOURCE,
            "applies_to": [DIAGNOSIS],
        },
    ]
