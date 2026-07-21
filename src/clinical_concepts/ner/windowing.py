"""Sliding token-window planning with global character coordinates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

from clinical_concepts.ner.alignment import AlignmentError


@dataclass(frozen=True, slots=True)
class TokenWindow:
    index: int
    token_start: int
    token_end: int
    char_start: int
    char_end: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def build_sliding_windows(
    offsets: Sequence[Sequence[int]],
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[TokenWindow]:
    """Create overlapping windows over document-level token offsets."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if not 0 <= overlap_tokens < max_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap < max_tokens")

    normalized = [(int(value[0]), int(value[1])) for value in offsets]
    previous_end = 0
    for index, (start, end) in enumerate(normalized):
        if not 0 <= start < end:
            raise AlignmentError(f"window token offset {index} is invalid")
        if start < previous_end:
            raise AlignmentError(f"window token offset {index} overlaps or is out of order")
        previous_end = end

    token_count = len(normalized)
    if token_count == 0:
        return []
    if token_count <= max_tokens:
        return [
            TokenWindow(0, 0, token_count, normalized[0][0], normalized[-1][1])
        ]

    step = max_tokens - overlap_tokens
    starts = [0]
    while starts[-1] + max_tokens < token_count:
        next_start = starts[-1] + step
        if next_start + max_tokens >= token_count:
            next_start = token_count - max_tokens
        if next_start <= starts[-1]:
            break
        starts.append(next_start)

    return [
        TokenWindow(
            index=index,
            token_start=start,
            token_end=min(start + max_tokens, token_count),
            char_start=normalized[start][0],
            char_end=normalized[min(start + max_tokens, token_count) - 1][1],
        )
        for index, start in enumerate(starts)
    ]


def validate_token_window_coverage(token_count: int, windows: Sequence[TokenWindow]) -> None:
    """Require every document token to occur in at least one window."""

    if token_count == 0:
        if windows:
            raise AlignmentError("empty token sequence must not have windows")
        return
    covered: set[int] = set()
    for window in windows:
        if not 0 <= window.token_start < window.token_end <= token_count:
            raise AlignmentError(f"window {window.index} has invalid token bounds")
        covered.update(range(window.token_start, window.token_end))
    missing = sorted(set(range(token_count)) - covered)
    if missing:
        raise AlignmentError(f"sliding windows do not cover token indexes {missing[:10]}")


def validate_entity_window_coverage(
    entities: Iterable[dict[str, Any]],
    windows: Sequence[TokenWindow],
) -> None:
    """Require each gold entity to fit completely inside at least one window."""

    for index, entity in enumerate(entities):
        position = entity.get("position")
        if not isinstance(position, (list, tuple)) or len(position) != 2:
            raise AlignmentError(f"entity {index} has an invalid position")
        start, end = int(position[0]), int(position[1])
        if not any(
            window.char_start <= start and end <= window.char_end for window in windows
        ):
            raise AlignmentError(
                f"entity {index} [{start}, {end}) crosses every sliding-window boundary; "
                "increase overlap_tokens or max_tokens"
            )
