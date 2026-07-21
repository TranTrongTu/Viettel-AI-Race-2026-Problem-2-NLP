"""Entity spans learned only from an explicitly supervised training split."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from clinical_concepts.knowledge_base.text import normalize_term
from clinical_concepts.schema import LAB_RESULT, InternalSpan


SOURCE_NAME = "official_train_lexicon"
_TERMINAL = "\0"
_RAW_TOKEN_RE = re.compile(r"[^\W_]+(?:[.,][0-9]+)?", flags=re.UNICODE)


@dataclass(frozen=True, slots=True)
class _TextToken:
    normalized: str
    start: int
    end: int


def _tokenize(text: str) -> list[_TextToken]:
    tokens: list[_TextToken] = []
    for match in _RAW_TOKEN_RE.finditer(text):
        for value in normalize_term(match.group(0)).split():
            tokens.append(_TextToken(value, match.start(), match.end()))
    return tokens


class _TypedTrie:
    def __init__(self) -> None:
        self.root: dict[str, dict[str, Any]] = {}

    def add(self, tokens: tuple[str, ...], entry: dict[str, Any]) -> None:
        node = self.root
        for token in tokens:
            node = node.setdefault(token, {})
        node[_TERMINAL] = entry

    def longest_matches(
        self, tokens: list[_TextToken]
    ) -> Iterable[tuple[int, int, dict[str, Any]]]:
        for start in range(len(tokens)):
            node = self.root
            longest: tuple[int, dict[str, Any]] | None = None
            for index in range(start, len(tokens)):
                child = node.get(tokens[index].normalized)
                if child is None:
                    break
                node = child
                entry = node.get(_TERMINAL)
                if entry is not None:
                    longest = (index + 1, entry)
            if longest is not None:
                yield start, longest[0], longest[1]


class SupervisedEntityLexicon:
    """Load a provenance-bearing mention lexicon and recover original offsets."""

    def __init__(
        self,
        path: str | Path,
        *,
        minimum_type_purity: float = 0.8,
        minimum_frequency: int = 1,
        minimum_candidate_agreement: float = 0.75,
        include_lab_results: bool = False,
    ) -> None:
        if not 0.0 <= minimum_type_purity <= 1.0:
            raise ValueError("minimum_type_purity must be in [0, 1]")
        if minimum_frequency < 1:
            raise ValueError("minimum_frequency must be positive")
        if not 0.0 <= minimum_candidate_agreement <= 1.0:
            raise ValueError("minimum_candidate_agreement must be in [0, 1]")
        source = Path(path)
        value = json.loads(source.read_text(encoding="utf-8"))
        if value.get("artifact_role") != "supervised_train_entity_lexicon":
            raise ValueError(f"unsupported supervised lexicon artifact: {source}")
        if value.get("source_dataset_role") != "official_train":
            raise ValueError("supervised lexicon must originate from official_train")

        self.path = source
        self.minimum_candidate_agreement = minimum_candidate_agreement
        self.trie = _TypedTrie()
        self.entries: dict[tuple[str, str], dict[str, Any]] = {}
        self.memory_entries: dict[tuple[str, str], dict[str, Any]] = {}
        for entry in value.get("entries", []):
            normalized = str(entry["normalized"])
            entity_type = str(entry["type"])
            self.memory_entries[(normalized, entity_type)] = entry
            count = int(entry["type_count"])
            purity = float(entry["type_purity"])
            if count < minimum_frequency or purity < minimum_type_purity:
                continue
            if entity_type == LAB_RESULT and not include_lab_results:
                continue
            tokens = tuple(normalized.split())
            if not tokens:
                continue
            self.entries[(normalized, entity_type)] = entry
            self.trie.add(tokens, entry)

    def extract(self, text: str) -> list[InternalSpan]:
        tokens = _tokenize(text)
        spans: list[InternalSpan] = []
        for token_start, token_end, entry in self.trie.longest_matches(tokens):
            start = tokens[token_start].start
            end = tokens[token_end - 1].end
            count = int(entry["type_count"])
            purity = float(entry["type_purity"])
            confidence = min(0.985, 0.90 + 0.04 * purity + 0.01 * min(count, 4))
            spans.append(
                InternalSpan(
                    start=start,
                    end=end,
                    text=text[start:end],
                    type=str(entry["type"]),
                    source=SOURCE_NAME,
                    confidence=confidence,
                    metadata={
                        "provenance": "organizer_official_part2_train",
                        "type_purity": purity,
                        "training_frequency": count,
                    },
                )
            )
        return spans

    def candidates(self, mention: str, entity_type: str) -> list[str] | None:
        entry = self.memory_entries.get((normalize_term(mention.strip()), entity_type))
        if entry is None:
            return None
        candidate_memory = entry.get("candidate_memory")
        if not isinstance(candidate_memory, dict):
            return None
        if float(candidate_memory.get("agreement", 0.0)) < self.minimum_candidate_agreement:
            return None
        values = candidate_memory.get("candidates")
        if not isinstance(values, list) or not values:
            return None
        return [str(value) for value in values]

    def assertions(
        self,
        mention: str,
        entity_type: str,
        *,
        minimum_agreement: float = 0.8,
    ) -> list[str] | None:
        if not 0.0 <= minimum_agreement <= 1.0:
            raise ValueError("minimum_agreement must be in [0, 1]")
        entry = self.memory_entries.get((normalize_term(mention.strip()), entity_type))
        if entry is None:
            return None
        assertion_memory = entry.get("assertion_memory")
        if not isinstance(assertion_memory, dict):
            return None
        if float(assertion_memory.get("agreement", 0.0)) < minimum_agreement:
            return None
        values = assertion_memory.get("assertions")
        if not isinstance(values, list):
            return None
        return [str(value) for value in values]

    def statistics(self) -> dict[str, int]:
        return {"loaded_entries": len(self.entries)}
