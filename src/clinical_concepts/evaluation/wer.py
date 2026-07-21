"""Word error rate used by the approximate local evaluator."""

from __future__ import annotations

import re

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Tokenize words and punctuation consistently for local scoring."""

    return TOKEN_PATTERN.findall(text.casefold())


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Return Levenshtein distance over tokens divided by reference length."""

    reference_tokens = tokenize(reference)
    hypothesis_tokens = tokenize(hypothesis)

    if not reference_tokens:
        return 0.0 if not hypothesis_tokens else 1.0

    previous = list(range(len(hypothesis_tokens) + 1))
    for reference_index, reference_token in enumerate(reference_tokens, start=1):
        current = [reference_index]
        for hypothesis_index, hypothesis_token in enumerate(hypothesis_tokens, start=1):
            substitution_cost = 0 if reference_token == hypothesis_token else 1
            current.append(
                min(
                    previous[hypothesis_index] + 1,
                    current[hypothesis_index - 1] + 1,
                    previous[hypothesis_index - 1] + substitution_cost,
                )
            )
        previous = current

    return previous[-1] / len(reference_tokens)


def text_similarity(reference: str, hypothesis: str) -> float:
    """Return a bounded approximation of the competition's ``1 - WER`` score."""

    return max(0.0, min(1.0, 1.0 - word_error_rate(reference, hypothesis)))
