"""The registry: what it refuses to build, and what it guarantees about order."""

from __future__ import annotations

from typing import Any

import pytest

from cortex.tools import Registry, ToolResult
from tests.stubtools import StubTool


class WriteTool(StubTool):
    """A tool that proposes rather than performs."""

    def proposes_write(self) -> None: ...


def test_names_are_sorted_regardless_of_construction_order() -> None:
    registry = Registry(StubTool("zulu"), StubTool("alpha"), StubTool("mike"))
    assert registry.names() == ["alpha", "mike", "zulu"]


def test_definitions_follow_the_sorted_names_and_are_stable() -> None:
    """The definitions go into the prompt, so an unstable order would defeat
    provider-side prompt caching and make every assertion on it flaky."""
    first = Registry(StubTool("b"), StubTool("a"), StubTool("c")).definitions()
    second = Registry(StubTool("c"), StubTool("b"), StubTool("a")).definitions()
    assert [d.name for d in first] == ["a", "b", "c"]
    assert [d.name for d in first] == [d.name for d in second]


def test_a_definition_carries_the_tools_description_and_schema() -> None:
    tool = StubTool("only", description="does one thing")
    definition = Registry(tool).definitions()[0]
    assert definition.description == "does one thing"
    assert definition.parameters == tool.schema


def test_get_returns_none_for_a_name_that_is_not_registered() -> None:
    assert Registry(StubTool("known")).get("hallucinated") is None


def test_a_duplicate_name_is_refused_at_construction() -> None:
    """It would silently shadow a capability, which is far cheaper to catch at
    startup than halfway through a paid run."""
    with pytest.raises(ValueError, match="duplicate tool name 'twice'"):
        Registry(StubTool("twice"), StubTool("twice"))


def test_an_empty_name_is_refused() -> None:
    with pytest.raises(ValueError, match="empty name"):
        Registry(StubTool(""))


def test_a_schema_that_is_not_a_json_object_is_refused() -> None:
    """A malformed schema is rejected by the provider on every single call."""
    broken: Any = StubTool("broken")
    broken._schema = "not a schema"
    with pytest.raises(ValueError, match="invalid schema"):
        Registry(broken)


def test_a_schema_that_cannot_be_serialised_is_refused() -> None:
    broken = StubTool("broken", schema={"type": "object", "default": object()})
    with pytest.raises(ValueError, match="invalid schema"):
        Registry(broken)


def test_a_read_only_registry_reports_no_write_tools() -> None:
    """Empty write_names is what tells the prompt this run cannot write at all."""
    assert Registry(StubTool("a"), StubTool("b")).write_names() == []


def test_write_names_reports_only_the_proposing_tools_sorted() -> None:
    registry = Registry(WriteTool("z_write"), StubTool("read"), WriteTool("a_write"))
    assert registry.write_names() == ["a_write", "z_write"]


def test_the_registry_reports_its_size() -> None:
    assert len(Registry(StubTool("a"), StubTool("b"))) == 2


def test_a_stub_tool_satisfies_the_contract() -> None:
    tool = StubTool("probe", behaviour=lambda args: ToolResult(content=args))
    assert Registry(tool).get("probe") is tool
    assert tool.execute('{"q":"x"}').content == '{"q":"x"}'
