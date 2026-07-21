"""Jaccard similarity for assertion and candidate sets."""

from __future__ import annotations

from collections.abc import Iterable


def jaccard_similarity(reference: Iterable[str], hypothesis: Iterable[str]) -> float:
    reference_set = set(reference)
    hypothesis_set = set(hypothesis)

    if not reference_set and not hypothesis_set:
        return 1.0

    return len(reference_set & hypothesis_set) / len(reference_set | hypothesis_set)
