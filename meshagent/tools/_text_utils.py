from __future__ import annotations

import re

from meshagent.api import RoomException
from meshagent.api.bounded_regex import (
    MAX_INPUT_BYTES,
    RegexLimitError,
    matching_indices,
    matching_indices_async,
)

DEFAULT_TOOL_MAX_LENGTH = 20000
TRUNCATION_NOTICE = "\n\n[results were truncated. Use offset to read more.]"


def validate_max_length(*, max_length: int, tool_name: str) -> int:
    if isinstance(max_length, bool) or not isinstance(max_length, int):
        raise ValueError(f"{tool_name} max_length must be an integer")
    if max_length <= 0:
        raise ValueError(f"{tool_name} max_length must be greater than 0")
    return max_length


def normalize_offset(*, value: object) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise RoomException("offset must be null or a non-negative integer")
    if value < 0:
        raise RoomException("offset must be a non-negative integer")
    return value


def normalize_context_lines(*, value: object, parameter_name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        raise RoomException(f"{parameter_name} must be null or a non-negative integer")
    if value < 0:
        raise RoomException(f"{parameter_name} must be a non-negative integer")
    return value


def truncate_text(
    *,
    text: str,
    offset: int,
    max_length: int,
    truncation_notice: str = TRUNCATION_NOTICE,
) -> str:
    if offset >= len(text):
        return ""

    remaining = text[offset:]
    if len(remaining) <= max_length:
        return remaining

    keep_length = max_length - len(truncation_notice)
    if keep_length <= 0:
        return truncation_notice[:max_length]
    return remaining[:keep_length] + truncation_notice


def grep_text(
    *,
    text: str,
    pattern: str,
    start_line: int = 1,
    before: int = 0,
    after: int = 0,
) -> str:
    normalized_pattern, lines = _grep_input(text, pattern)
    try:
        indices = matching_indices(normalized_pattern, lines)
    except re.error as ex:
        raise RoomException(f"invalid regular expression pattern: {ex}") from ex
    return _format_grep(lines, indices, start_line, before, after)


async def grep_text_async(
    *,
    text: str,
    pattern: str,
    start_line: int = 1,
    before: int = 0,
    after: int = 0,
) -> str:
    normalized_pattern, lines = _grep_input(text, pattern)
    try:
        indices = await matching_indices_async(normalized_pattern, lines)
    except re.error as ex:
        raise RoomException(f"invalid regular expression pattern: {ex}") from ex
    return _format_grep(lines, indices, start_line, before, after)


def _grep_input(text: str, pattern: str) -> tuple[str, list[str]]:
    normalized_pattern = pattern.strip()
    if normalized_pattern == "":
        raise RoomException("pattern must not be empty")
    if len(text) > MAX_INPUT_BYTES:
        raise RegexLimitError("regular expression input limit exceeded")
    return normalized_pattern, text.splitlines()


def _format_grep(
    lines: list[str],
    matched_indices: list[int],
    start_line: int,
    before: int,
    after: int,
) -> str:
    if len(matched_indices) == 0:
        return "No matches found."

    # Matching indices are sorted. Add each context line at most once, even
    # when a caller requests overlapping context around every matching line.
    ordered_indices: list[int] = []
    last_end = 0
    for match_index in matched_indices:
        start = max(last_end, 0, match_index - before)
        end = min(len(lines), match_index + after + 1)
        ordered_indices.extend(range(start, end))
        last_end = max(last_end, end)

    matched_set = set(matched_indices)
    results: list[str] = []
    previous_index: int | None = None
    for line_index in ordered_indices:
        if previous_index is not None and line_index > previous_index + 1:
            results.append("--")

        line_number = start_line + line_index
        separator = ":" if line_index in matched_set else "-"
        results.append(f"{line_number}{separator} {lines[line_index]}")
        previous_index = line_index

    return "\n".join(results)
