"""Argument validation and canonical JSON.

A deliberately small validator rather than a JSON Schema library: every schema
here is a flat object of scalars and string arrays, and we own all of them. The
messages are written for the MODEL to read — the loop feeds them back as an
observation — so each names the offending argument, and all of them are joined
into one sorted message so three mistakes cost one round trip.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from cortex.tools.base import InvalidArgumentError

# Decimal keeps the literal the model wrote and tells 1.5 from 1. bool is checked
# before int everywhere below, or `true` would satisfy `integer`.
_Number = int | Decimal


def validate(schema: dict[str, Any], args: str) -> None:
    """Check model-produced arguments against a tool's JSON Schema."""
    declared_type = schema.get("type", "")
    if declared_type and declared_type != "object":
        # The schema is ours, not the model's, so this is our bug.
        raise InvalidArgumentError(f"tool schema root must be an object, got {declared_type!r}")

    properties = schema.get("properties") or {}
    required = schema.get("required") or []
    allow_unknown = bool(schema.get("additionalProperties", False))

    values = _decode_args(args)
    problems: list[str] = []

    for name in required:
        if name not in values:
            problems.append(f'"{name}" is required but was not provided')

    for name in sorted(values):
        if name not in properties:
            # An invented argument usually means the tool was misread; dropping
            # it silently yields a confidently wrong result, not a correction.
            if not allow_unknown:
                expected = ", ".join(sorted(properties))
                problems.append(f'"{name}" is not a recognized argument (expected: {expected})')
            continue
        problem = _validate_value(name, properties[name], values[name])
        if problem:
            problems.append(problem)

    if problems:
        problems.sort()
        raise InvalidArgumentError("invalid arguments: " + "; ".join(problems))


def _decode_args(args: str) -> dict[str, Any]:
    """Parse the model's arguments. Providers spell "none" as "", "{}" or "null"."""
    trimmed = args.strip()
    if not trimmed or trimmed == "null":
        return {}
    try:
        values = json.loads(trimmed, parse_float=Decimal)
    except ValueError as exc:
        raise InvalidArgumentError(f"arguments are not a valid JSON object: {exc}") from exc
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise InvalidArgumentError(
            f"arguments are not a valid JSON object: got {_describe(values)}"
        )
    return values


def _validate_value(name: str, node: Any, value: Any) -> str:
    """Check one argument, returning a problem or ""."""
    # A null property in a schema is not worth crashing the loop over, and the
    # registry's serialisability check would not catch it.
    if not isinstance(node, dict):
        return ""
    for check in (_check_type, _check_enum, _check_range):
        problem = check(name, node, value)
        if problem:
            return problem
    return ""


def _check_type(name: str, node: dict[str, Any], value: Any) -> str:
    declared = node.get("type", "")
    if not declared:
        return ""
    if declared == "string":
        return "" if isinstance(value, str) else _type_error(name, "a string", value)
    if declared == "boolean":
        return "" if isinstance(value, bool) else _type_error(name, "true or false", value)
    if declared == "integer":
        if isinstance(value, bool) or not isinstance(value, int | Decimal):
            return _type_error(name, "an integer", value)
        if not _is_whole(value):
            return f'"{name}" must be a whole number, got {value}'
        return ""
    if declared == "number":
        if isinstance(value, bool) or not isinstance(value, int | Decimal):
            return _type_error(name, "a number", value)
        return ""
    if declared == "array":
        if not isinstance(value, list):
            return _type_error(name, "an array", value)
        items = node.get("items")
        if items is None:
            return ""
        for index, item in enumerate(value):
            problem = _validate_value(f"{name}[{index}]", items, item)
            if problem:
                return problem
        return ""
    if declared == "object":
        return "" if isinstance(value, dict) else _type_error(name, "an object", value)
    return f'tool schema for "{name}" declares unsupported type {declared!r}'


def _is_whole(value: _Number) -> bool:
    """10.0 counts: draft 6 says so, models emit it, and canonical_json already
    collapses it to the same dedupe key."""
    if isinstance(value, int):
        return True
    return value == value.to_integral_value()


def _check_enum(name: str, node: dict[str, Any], value: Any) -> str:
    enum = node.get("enum") or []
    if not enum:
        return ""
    allowed = [_scalar(candidate) for candidate in enum]
    got = _scalar(value)
    if got in allowed:
        return ""
    return f'"{name}" must be one of [{", ".join(allowed)}], got {got}'


def _check_range(name: str, node: dict[str, Any], value: Any) -> str:
    minimum = node.get("minimum")
    maximum = node.get("maximum")
    if minimum is None and maximum is None:
        return ""
    # A non-number already failed the type check, or the node is untyped.
    if isinstance(value, bool) or not isinstance(value, int | Decimal):
        return ""
    if minimum is not None and value < minimum:
        return f'"{name}" must be at least {_bound(minimum)}, got {value}'
    if maximum is not None and value > maximum:
        return f'"{name}" must be at most {_bound(maximum)}, got {value}'
    return ""


def _type_error(name: str, want: str, got: Any) -> str:
    return f'"{name}" must be {want}, got {_describe(got)}'


def _describe(value: Any) -> str:
    """Name the JSON type of a decoded value, for the model to read."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return f"the boolean {_scalar(value)}"
    if isinstance(value, str):
        return f'the string "{value}"'
    if isinstance(value, int | Decimal):
        return f"the number {value}"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "an object"
    return "an unexpected value"


def _scalar(value: Any) -> str:
    """Render a scalar for enum comparison. Booleans stay lowercase, as JSON
    spells them — telling the model `True` is not an option invites a re-guess."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value
    if isinstance(value, int | Decimal):
        return str(value)
    if isinstance(value, float):
        return _bound(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _bound(value: Any) -> str:
    """Render a minimum/maximum without a trailing ".0"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def canonical_json(raw: str) -> str:
    """The dedupe key: key order, whitespace and 10 vs 10.0 all collapse.

    Whole floats fold to integers because Go's json.Marshal does, and the write
    idempotency key hashes this — two backends must not key the same payload
    differently.
    """
    trimmed = raw.strip()
    if not trimmed or trimmed == "null":
        return "{}"
    try:
        value = json.loads(trimmed)
    except ValueError as exc:
        raise InvalidArgumentError(f"canonicalize arguments: {exc}") from exc
    return json.dumps(_fold(value), sort_keys=True, separators=(",", ":"))


def _fold(value: Any) -> Any:
    """Collapse whole floats to integers, recursively."""
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: _fold(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_fold(item) for item in value]
    return value
