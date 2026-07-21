"""Character-span to BIO/BILOU alignment with strict offset validation."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from clinical_concepts.schema import ENTITY_TYPES


SUPPORTED_SCHEMES = frozenset({"BIO", "BILOU"})


class AlignmentError(ValueError):
    """Raised when character spans cannot be represented by token tags."""


@dataclass(frozen=True, slots=True)
class TokenizedText:
    tokens: tuple[str, ...]
    offsets: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class DecodedSpan:
    start: int
    end: int
    type: str


def _is_word_character(character: str) -> bool:
    category = unicodedata.category(character)
    return character.isalnum() or character == "_" or category.startswith("M")


def tokenize_with_offsets(text: str) -> TokenizedText:
    """Tokenize deterministically while retaining exact character offsets.

    This dependency-free tokenizer is used for dataset auditing and export. A
    model tokenizer can later supply its own ``offset_mapping`` to the same
    alignment functions.
    """

    tokens: list[str] = []
    offsets: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            index += 1
            continue

        start = index
        if _is_word_character(text[index]):
            index += 1
            while index < len(text):
                character = text[index]
                if _is_word_character(character):
                    index += 1
                    continue
                if (
                    character in {".", ","}
                    and index > start
                    and index + 1 < len(text)
                    and text[index - 1].isdigit()
                    and text[index + 1].isdigit()
                ):
                    index += 1
                    continue
                break
        else:
            index += 1

        tokens.append(text[start:index])
        offsets.append((start, index))

    return TokenizedText(tokens=tuple(tokens), offsets=tuple(offsets))


def _coerce_offsets(
    text: str,
    offsets: Sequence[Sequence[int]],
) -> tuple[tuple[int, int], ...]:
    normalized: list[tuple[int, int]] = []
    previous_end = 0
    for index, raw_offset in enumerate(offsets):
        if len(raw_offset) != 2:
            raise AlignmentError(f"token offset {index} must contain two integers")
        start, end = int(raw_offset[0]), int(raw_offset[1])
        if (start, end) == (0, 0):
            normalized.append((start, end))
            continue
        if not 0 <= start < end <= len(text):
            raise AlignmentError(
                f"token offset {index} [{start}, {end}) is outside text length {len(text)}"
            )
        if start < previous_end:
            raise AlignmentError(f"token offset {index} overlaps or is out of order")
        previous_end = end
        normalized.append((start, end))
    return tuple(normalized)


def _coerce_entities(text: str, entities: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, entity in enumerate(entities):
        position = entity.get("position")
        if not isinstance(position, (list, tuple)) or len(position) != 2:
            raise AlignmentError(f"entity {index} has an invalid position")
        start, end = int(position[0]), int(position[1])
        entity_type = str(entity.get("type", ""))
        entity_text = entity.get("text")
        if entity_type not in ENTITY_TYPES:
            raise AlignmentError(f"entity {index} has unsupported type {entity_type!r}")
        if not 0 <= start < end <= len(text):
            raise AlignmentError(f"entity {index} span [{start}, {end}) is invalid")
        if entity_text != text[start:end]:
            raise AlignmentError(f"entity {index} text does not match its character span")
        normalized.append(
            {"index": index, "start": start, "end": end, "type": entity_type}
        )

    normalized.sort(key=lambda value: (value["start"], value["end"], value["type"]))
    for previous, current in zip(normalized, normalized[1:]):
        if current["start"] < previous["end"]:
            raise AlignmentError(
                "overlapping entities cannot be represented by one BIO/BILOU sequence: "
                f"entity {previous['index']} and entity {current['index']}"
            )
    return normalized


def _tags_for_entity(entity_type: str, token_count: int, scheme: str) -> list[str]:
    if scheme == "BIO":
        return [f"B-{entity_type}"] + [f"I-{entity_type}"] * (token_count - 1)
    if token_count == 1:
        return [f"U-{entity_type}"]
    return (
        [f"B-{entity_type}"]
        + [f"I-{entity_type}"] * (token_count - 2)
        + [f"L-{entity_type}"]
    )


def align_entities_to_tags(
    text: str,
    entities: Iterable[dict[str, Any]],
    offsets: Sequence[Sequence[int]],
    *,
    scheme: str = "BILOU",
) -> list[str | None]:
    """Align exact character entities to token tags.

    ``None`` is assigned to special tokens represented by ``(0, 0)``. The
    function fails rather than silently dropping truncated entities or spans
    that cut through a token.
    """

    normalized_scheme = scheme.upper()
    if normalized_scheme not in SUPPORTED_SCHEMES:
        raise AlignmentError(f"unsupported tagging scheme: {scheme}")

    normalized_offsets = _coerce_offsets(text, offsets)
    normalized_entities = _coerce_entities(text, entities)
    tags: list[str | None] = [
        None if offset == (0, 0) else "O" for offset in normalized_offsets
    ]

    for entity in normalized_entities:
        start = entity["start"]
        end = entity["end"]
        token_indexes = [
            index
            for index, (token_start, token_end) in enumerate(normalized_offsets)
            if (token_start, token_end) != (0, 0)
            and token_start < end
            and token_end > start
        ]
        if not token_indexes:
            raise AlignmentError(
                f"entity {entity['index']} [{start}, {end}) is not covered by token offsets; "
                "the sequence may be truncated"
            )

        first_start = normalized_offsets[token_indexes[0]][0]
        last_end = normalized_offsets[token_indexes[-1]][1]
        if first_start != start or last_end != end:
            if first_start > start or last_end < end:
                reason = "is not fully covered; the sequence may be truncated"
            else:
                reason = "does not align to token boundaries"
            raise AlignmentError(f"entity {entity['index']} [{start}, {end}) {reason}")

        for token_index in token_indexes:
            token_start, token_end = normalized_offsets[token_index]
            if token_start < start or token_end > end:
                raise AlignmentError(
                    f"entity {entity['index']} [{start}, {end}) cuts through token "
                    f"{token_index} [{token_start}, {token_end})"
                )
            if tags[token_index] != "O":
                raise AlignmentError(f"token {token_index} is assigned to multiple entities")

        entity_tags = _tags_for_entity(
            entity["type"], len(token_indexes), normalized_scheme
        )
        for token_index, tag in zip(token_indexes, entity_tags):
            tags[token_index] = tag

    return tags


def _split_tag(tag: str) -> tuple[str, str]:
    if tag == "O":
        return "O", ""
    if "-" not in tag:
        raise AlignmentError(f"invalid tag {tag!r}")
    prefix, entity_type = tag.split("-", 1)
    if entity_type not in ENTITY_TYPES:
        raise AlignmentError(f"tag has unsupported entity type: {tag!r}")
    return prefix, entity_type


def decode_tags(
    offsets: Sequence[Sequence[int]],
    tags: Sequence[str | None],
    *,
    scheme: str = "BILOU",
) -> list[DecodedSpan]:
    """Decode tags back to global character spans and validate transitions."""

    normalized_scheme = scheme.upper()
    if normalized_scheme not in SUPPORTED_SCHEMES:
        raise AlignmentError(f"unsupported tagging scheme: {scheme}")
    if len(offsets) != len(tags):
        raise AlignmentError("offset and tag counts differ")

    normalized_offsets = tuple((int(value[0]), int(value[1])) for value in offsets)
    decoded: list[DecodedSpan] = []
    open_start: int | None = None
    open_end: int | None = None
    open_type: str | None = None

    def close_open() -> None:
        nonlocal open_start, open_end, open_type
        if open_start is not None and open_end is not None and open_type is not None:
            decoded.append(DecodedSpan(open_start, open_end, open_type))
        open_start = None
        open_end = None
        open_type = None

    for index, ((start, end), tag) in enumerate(zip(normalized_offsets, tags)):
        if tag is None:
            if (start, end) != (0, 0):
                raise AlignmentError(f"non-special token {index} cannot have a null tag")
            continue
        if (start, end) == (0, 0):
            raise AlignmentError(f"special token {index} must have a null tag")

        prefix, entity_type = _split_tag(tag)
        if prefix == "O":
            if normalized_scheme == "BILOU" and open_start is not None:
                raise AlignmentError("BILOU entity ended without an L tag")
            close_open()
        elif prefix == "U":
            if normalized_scheme != "BILOU" or open_start is not None:
                raise AlignmentError(f"invalid U transition at token {index}")
            decoded.append(DecodedSpan(start, end, entity_type))
        elif prefix == "B":
            if normalized_scheme == "BILOU" and open_start is not None:
                raise AlignmentError("BILOU entity ended without an L tag")
            close_open()
            open_start, open_end, open_type = start, end, entity_type
        elif prefix == "I":
            if open_start is None or open_type != entity_type:
                raise AlignmentError(f"invalid I transition at token {index}")
            open_end = end
        elif prefix == "L":
            if (
                normalized_scheme != "BILOU"
                or open_start is None
                or open_type != entity_type
            ):
                raise AlignmentError(f"invalid L transition at token {index}")
            open_end = end
            close_open()
        else:
            raise AlignmentError(f"tag prefix {prefix!r} is invalid for {normalized_scheme}")

    if open_start is not None:
        if normalized_scheme == "BILOU":
            raise AlignmentError("BILOU entity ended without an L tag")
        close_open()
    return decoded


def validate_tag_round_trip(
    text: str,
    entities: Iterable[dict[str, Any]],
    offsets: Sequence[Sequence[int]],
    tags: Sequence[str | None],
    *,
    scheme: str = "BILOU",
) -> None:
    """Require decoded model tags to reproduce all source spans exactly."""

    expected = [
        DecodedSpan(entity["start"], entity["end"], entity["type"])
        for entity in _coerce_entities(text, entities)
    ]
    actual = decode_tags(offsets, tags, scheme=scheme)
    if actual != expected:
        raise AlignmentError(f"tag round trip differs: expected {expected}, got {actual}")
