"""Prompt assembly. The prompt is evidence — `run_started` stores the exact text
a run used — so the demo bytes are pinned to a golden file."""

from __future__ import annotations

from pathlib import Path

import pytest

from cortex.agent.prompt import (
    CROSS_SOURCE_GUIDE,
    GUIDE_GMAIL,
    GUIDE_JIRA,
    GUIDE_NOTION,
    KNOWLEDGE_BASE_GUIDE,
    MODE_USER,
    PROMPT_HEAD,
    PROMPT_RULES,
    PROMPT_TAIL,
    READ_ONLY_RULE,
    SINGLE_SOURCE_GUIDE,
    SYSTEM_PROMPT,
    WRITE_RULE,
    Sources,
    build_system_prompt,
)

GOLDEN = Path(__file__).parent / "golden" / "demo_system_prompt.txt"


def test_the_demo_prompt_is_byte_identical_to_its_golden_copy() -> None:
    """Eval baselines are pinned to these bytes, and a trace replayed after an
    edit must still show what its model was actually told."""
    assert SYSTEM_PROMPT == GOLDEN.read_text()


def test_the_demo_prompt_is_exactly_the_concatenation_of_its_fragments() -> None:
    from cortex.agent.prompt import DEMO_SOURCE_LEAD

    assert SYSTEM_PROMPT == (
        PROMPT_HEAD
        + DEMO_SOURCE_LEAD
        + GUIDE_JIRA
        + GUIDE_NOTION
        + GUIDE_GMAIL
        + KNOWLEDGE_BASE_GUIDE
        + CROSS_SOURCE_GUIDE
        + PROMPT_RULES
        + READ_ONLY_RULE
        + PROMPT_TAIL
    )


def test_a_read_only_registry_gets_the_read_only_rule() -> None:
    rendered = build_system_prompt("2026-09-14", [], Sources(), can_write=False)
    assert READ_ONLY_RULE in rendered
    assert WRITE_RULE not in rendered


def test_a_registry_with_write_tools_gets_the_write_rule() -> None:
    """A model told its tools are read-only while holding a send tool has been
    lied to, and will either refuse or ignore the instruction."""
    rendered = build_system_prompt("2026-09-14", [], Sources(), can_write=True)
    assert WRITE_RULE in rendered
    assert READ_ONLY_RULE not in rendered


def test_the_date_is_appended() -> None:
    """Almost every question here is implicitly relative, and a model with no
    clock will either refuse or invent one."""
    rendered = build_system_prompt("2026-09-14", [], Sources(), can_write=False)
    assert rendered.endswith("\n\nToday's date is 2026-09-14.")


def test_the_tool_list_is_appended_in_the_order_it_is_given() -> None:
    rendered = build_system_prompt(
        "2026-09-14", ["jira_get_issue", "notion_search"], Sources(), can_write=False
    )
    assert rendered.endswith("Tools available: jira_get_issue, notion_search.")


def test_user_mode_names_only_the_connected_systems() -> None:
    """An agent promised three systems and given one spends its iterations
    discovering the lie."""
    rendered = build_system_prompt(
        "2026-09-14", [], Sources(mode=MODE_USER, connected=("jira", "gmail")), can_write=False
    )
    assert "you can see JIRA and GMAIL" in rendered
    assert GUIDE_JIRA in rendered
    assert GUIDE_GMAIL in rendered
    assert GUIDE_NOTION not in rendered
    assert KNOWLEDGE_BASE_GUIDE not in rendered


def test_user_mode_with_one_source_swaps_in_the_single_source_guide() -> None:
    """The cross-source examples would send a jira-only agent chasing tools it
    does not have."""
    rendered = build_system_prompt(
        "2026-09-14", [], Sources(mode=MODE_USER, connected=("jira",)), can_write=False
    )
    assert SINGLE_SOURCE_GUIDE in rendered
    assert CROSS_SOURCE_GUIDE not in rendered
    assert "the system this user connected" in rendered


def test_user_mode_numbers_the_missing_knowledge_base_step() -> None:
    """A model told to follow a numbered method should not go looking for a
    step that is not there."""
    rendered = build_system_prompt(
        "2026-09-14", [], Sources(mode=MODE_USER, connected=("jira", "notion")), can_write=False
    )
    assert "5. There is no knowledge base for this run" in rendered


@pytest.mark.parametrize(
    ("connected", "expected"),
    [
        (("jira",), "JIRA"),
        (("jira", "gmail"), "JIRA and GMAIL"),
        (("jira", "notion", "gmail"), "JIRA, NOTION and GMAIL"),
    ],
)
def test_the_connected_list_reads_as_english(connected: tuple[str, ...], expected: str) -> None:
    rendered = build_system_prompt(
        "2026-09-14", [], Sources(mode=MODE_USER, connected=connected), can_write=False
    )
    assert f"you can see {expected} — the" in rendered
