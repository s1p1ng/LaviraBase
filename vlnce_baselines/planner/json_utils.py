"""Strict extraction of one JSON object from a language-model reply."""

import json

MAX_REPLY_CHARS = 131072
MAX_JSON_DEPTH = 64


class JsonObjectError(ValueError):
    """Raised when a reply is missing an unambiguous valid JSON object."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("repeated JSON field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("non-finite JSON number")


def decode_json_object(text):
    """Return the single top-level JSON object contained in *text*."""
    if not isinstance(text, str) or not text.strip():
        raise JsonObjectError("empty reply")

    if len(text) > MAX_REPLY_CHARS:
        raise JsonObjectError("reply too large")
    fragments = []
    stack = []
    start = None
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        # Quotes in surrounding prose must not hide the actual JSON object.
        if char == '"' and stack:
            in_string = True
        elif char in "{[":
            if not stack:
                start = index
            stack.append(char)
            if len(stack) > MAX_JSON_DEPTH:
                raise JsonObjectError("JSON nesting too deep")
        elif char in "}]":
            if not stack or stack.pop() != {"}": "{", "]": "["}[char]:
                raise JsonObjectError("unmatched JSON delimiter")
            if not stack and start is not None:
                fragments.append(text[start:index + 1])
                start = None

    if stack or in_string:
        raise JsonObjectError("incomplete JSON object")
    if not fragments:
        raise JsonObjectError("no complete JSON object")
    if len(fragments) != 1:
        raise JsonObjectError("multiple JSON objects")
    try:
        value = json.loads(
            fragments[0], object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        raise JsonObjectError("invalid JSON object") from None
    if not isinstance(value, dict):
        raise JsonObjectError("JSON reply is not an object")
    return value
