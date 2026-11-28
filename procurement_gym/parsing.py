"""Pull the model's final JSON answer out of a free-text completion."""

from __future__ import annotations

import json
from typing import Any

# A real answer is a few hundred characters; anything this long is not one.
MAX_ANSWER_CHARS = 20_000


def _strip_reasoning(text: str) -> str:
    # Reasoning models emit <think>...</think> before the answer; only what follows the last
    # closing tag is the answer. An unclosed <think> means the answer never arrived.
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    if "<think>" in text:
        return ""
    return text


def _balanced_objects(text: str) -> list[str]:
    """Top-level `{...}` spans, honouring JSON string escapes inside objects."""
    spans: list[str] = []
    depth = 0
    start = 0
    in_string = False
    escaped = False
    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth > 0:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(text[start : i + 1])
    return spans


def extract_json_object(completion: Any) -> dict | None:
    """Return the last JSON object in a completion, or None when there is none.

    A dict is passed through unchanged, so graders accept structured outputs as well as text.
    """
    if isinstance(completion, dict):
        return completion
    if not isinstance(completion, str):
        return None
    for span in reversed(_balanced_objects(_strip_reasoning(completion))):
        if len(span) > MAX_ANSWER_CHARS:
            continue
        try:
            obj = json.loads(span)
        except (ValueError, RecursionError):
            # JSONDecodeError is a ValueError; pathologically nested output raises
            # RecursionError. Either way it is not an answer, and a reward must not crash.
            continue
        if isinstance(obj, dict):
            return obj
    return None
