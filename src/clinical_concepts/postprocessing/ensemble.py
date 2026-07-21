"""Conservative output-level ensembles for independently generated spans."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def _key(entity: dict[str, Any]) -> tuple[str, int, int]:
    start, end = entity["position"]
    return str(entity["type"]), int(start), int(end)


def _same_type_overlap(left: dict[str, Any], right: dict[str, Any]) -> bool:
    if left["type"] != right["type"]:
        return False
    left_start, left_end = left["position"]
    right_start, right_end = right["position"]
    return int(left_start) < int(right_end) and int(right_start) < int(left_end)


def merge_supported_secondary_entities(
    primary: Sequence[dict[str, Any]],
    secondary: Sequence[dict[str, Any]],
    *,
    add_types: Iterable[str],
    require_candidates: bool = True,
    reject_same_type_overlap: bool = True,
) -> list[dict[str, Any]]:
    """Keep the primary prediction and add only independently supported spans."""

    allowed_types = frozenset(add_types)
    selected = [dict(entity) for entity in primary]
    seen = {_key(entity) for entity in selected}
    for entity in secondary:
        if entity.get("type") not in allowed_types:
            continue
        if require_candidates and not entity.get("candidates"):
            continue
        key = _key(entity)
        if key in seen:
            continue
        if reject_same_type_overlap and any(
            _same_type_overlap(entity, existing) for existing in selected
        ):
            continue
        selected.append(dict(entity))
        seen.add(key)
    return sorted(
        selected,
        key=lambda entity: (
            int(entity["position"][0]),
            int(entity["position"][1]),
            str(entity["type"]),
        ),
    )


__all__ = ["merge_supported_secondary_entities"]
