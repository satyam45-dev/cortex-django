"""Argument validation and canonical JSON — both read by the model, not a
person: a message has to name the argument, and a key has to collapse two
spellings of the same call into one string."""

from __future__ import annotations

import pytest

from cortex.tools import InvalidArgumentError, canonical_json, validate

SEARCH_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "jql": {"type": "string", "description": "A JQL query"},
        "max_results": {"type": "integer", "minimum": 1, "maximum": 50},
    },
    "required": ["jql"],
}


def message_for(schema: dict[str, object], args: str) -> str:
    with pytest.raises(InvalidArgumentError) as caught:
        validate(schema, args)
    return str(caught.value)


# ------------------------------------------------------------- acceptance --


def test_a_well_formed_call_passes() -> None:
    validate(SEARCH_SCHEMA, '{"jql": "project = ATLAS", "max_results": 10}')


def test_omitting_an_optional_argument_passes() -> None:
    validate(SEARCH_SCHEMA, '{"jql": "project = ATLAS"}')


@pytest.mark.parametrize("args", ["", "   ", "null", "{}"])
def test_a_tool_with_no_required_arguments_accepts_every_spelling_of_nothing(args: str) -> None:
    """A tool whose arguments are all optional is legitimately called with any."""
    validate({"type": "object", "properties": {"q": {"type": "string"}}}, args)


def test_a_whole_number_written_as_a_float_satisfies_integer() -> None:
    """Draft 6 says a zero fractional part is an integer, and canonical_json
    already collapses the two forms to one dedupe key."""
    validate(SEARCH_SCHEMA, '{"jql": "x", "max_results": 10.0}')


# --------------------------------------------------------------- failures --


def test_a_missing_required_argument_names_it() -> None:
    assert message_for(SEARCH_SCHEMA, '{"max_results": 5}') == (
        'invalid arguments: "jql" is required but was not provided'
    )


def test_an_unknown_argument_is_rejected_and_the_real_ones_are_listed() -> None:
    """Dropping it silently yields a confidently wrong result, not a correction."""
    message = message_for(SEARCH_SCHEMA, '{"jql": "x", "project": "ATLAS"}')
    assert '"project" is not a recognized argument' in message
    assert "expected: jql, max_results" in message


def test_an_unknown_argument_is_accepted_when_the_schema_opts_in() -> None:
    schema = dict(SEARCH_SCHEMA, additionalProperties=True)
    validate(schema, '{"jql": "x", "whatever": 1}')


def test_a_wrong_type_names_the_argument_and_what_arrived() -> None:
    assert message_for(SEARCH_SCHEMA, '{"jql": 7}') == (
        'invalid arguments: "jql" must be a string, got the number 7'
    )


def test_a_fractional_value_fails_integer() -> None:
    assert message_for(SEARCH_SCHEMA, '{"jql": "x", "max_results": 1.5}') == (
        'invalid arguments: "max_results" must be a whole number, got 1.5'
    )


def test_true_does_not_satisfy_integer() -> None:
    """`isinstance(True, int)` is True, so a naive check hands the tool a
    boolean where it expected a count."""
    assert message_for(SEARCH_SCHEMA, '{"jql": "x", "max_results": true}') == (
        'invalid arguments: "max_results" must be an integer, got the boolean true'
    )


def test_a_value_below_minimum_is_rejected() -> None:
    assert message_for(SEARCH_SCHEMA, '{"jql": "x", "max_results": 0}') == (
        'invalid arguments: "max_results" must be at least 1, got 0'
    )


def test_a_value_above_maximum_is_rejected() -> None:
    assert message_for(SEARCH_SCHEMA, '{"jql": "x", "max_results": 99}') == (
        'invalid arguments: "max_results" must be at most 50, got 99'
    )


def test_a_value_outside_an_enum_lists_the_allowed_ones() -> None:
    schema: dict[str, object] = {
        "type": "object",
        "properties": {"order": {"type": "string", "enum": ["asc", "desc"]}},
    }
    assert message_for(schema, '{"order": "sideways"}') == (
        'invalid arguments: "order" must be one of [asc, desc], got sideways'
    )


def test_array_items_are_validated_and_the_index_is_named() -> None:
    schema: dict[str, object] = {
        "type": "object",
        "properties": {"labels": {"type": "array", "items": {"type": "string"}}},
    }
    assert '"labels[1]" must be a string' in message_for(schema, '{"labels": ["a", 2]}')


def test_three_bad_arguments_produce_one_joined_sorted_message() -> None:
    """One round trip to fix three mistakes, not three: every correction costs
    an iteration out of a budget of twelve."""
    message = message_for(SEARCH_SCHEMA, '{"jql": 1, "max_results": 99, "project": "ATLAS"}')

    assert message.startswith("invalid arguments: ")
    problems = message.removeprefix("invalid arguments: ").split("; ")
    assert len(problems) == 3
    assert problems == sorted(problems)
    assert any('"jql" must be a string' in p for p in problems)
    assert any('"max_results" must be at most 50' in p for p in problems)
    assert any('"project" is not a recognized argument' in p for p in problems)


def test_arguments_that_are_not_an_object_are_rejected() -> None:
    assert "not a valid JSON object" in message_for(SEARCH_SCHEMA, "[1, 2]")


def test_unparseable_arguments_are_rejected() -> None:
    assert "not a valid JSON object" in message_for(SEARCH_SCHEMA, '{"jql":')


# --------------------------------------------------------- canonical json --


def test_canonical_json_is_key_order_independent() -> None:
    assert canonical_json('{"b": 1, "a": 2}') == canonical_json('{"a": 2, "b": 1}')


def test_canonical_json_is_whitespace_independent() -> None:
    assert canonical_json('  {\n "a" :  1 \n}  ') == '{"a":1}'


def test_canonical_json_collapses_a_whole_float_to_an_integer() -> None:
    """Same dedupe key for a call spelled `10` and one spelled `10.0`."""
    assert canonical_json('{"n": 10.0}') == canonical_json('{"n": 10}') == '{"n":10}'


def test_canonical_json_is_stable_for_nested_objects_and_arrays() -> None:
    left = canonical_json('{"z": [{"b": 1, "a": [2, 1]}], "y": {"d": 4, "c": 3}}')
    right = canonical_json('{"y": {"c": 3, "d": 4}, "z": [{"a": [2, 1], "b": 1}]}')
    assert left == right == '{"y":{"c":3,"d":4},"z":[{"a":[2,1],"b":1}]}'


def test_canonical_json_preserves_array_order() -> None:
    """Sorting would let two different calls share a cache entry."""
    assert canonical_json('{"a": [2, 1]}') != canonical_json('{"a": [1, 2]}')


@pytest.mark.parametrize("empty", ["", "   ", "null"])
def test_canonical_json_renders_nothing_as_an_empty_object(empty: str) -> None:
    assert canonical_json(empty) == "{}"


def test_canonical_json_rejects_invalid_json() -> None:
    with pytest.raises(InvalidArgumentError):
        canonical_json('{"q":')
