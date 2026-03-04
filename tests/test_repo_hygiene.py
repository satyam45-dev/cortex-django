"""Properties of the repository tree itself, rather than of any Python module.

The public tree must not reference the private planning workspace it was built
from. That workspace — the specs, the plan, the decisions record, the agent
configuration — is excluded from git, and this test is what keeps a stray
reference to it from leaking into a file that *is* tracked.

Every pattern string below is **split mid-word**, so that this file, once
tracked, can never match its own patterns. The check stays self-enforcing
without having to exempt itself — and an exempt file, in a test whose entire
point is "nothing is exempt", would be exactly the hole worth having.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# (name, extended-regex). Assembled from fragments — see the module docstring.
PRIVATE_PATTERNS: list[tuple[str, str]] = [
    (
        "internal requirement and test ids",
        "RE" + r"Q-(FND|LOOP|TRACE|IDENT|WRITE)-[0-9]"
        "|TE" + r"ST-(FND|LOOP|TRACE|IDENT|WRITE)-[0-9]",
    ),
    (
        "private planning document names",
        "PL" + r"AN\.md" "|DECIS" + r"IONS\.md" "|CLA" + r"UDE\.md",
    ),
    ("per-feature spec paths", "spe" + "cs/"),
    ("agent configuration directory", r"\.cla" + "ude/"),
]


def _is_git_repo() -> bool:
    if shutil.which("git") is None:
        return False
    result = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.skipif(not _is_git_repo(), reason="not a git working tree")
@pytest.mark.parametrize(
    ("name", "pattern"), PRIVATE_PATTERNS, ids=[n for n, _ in PRIVATE_PATTERNS]
)
def test_working_tree_has_no_private_planning_references(name: str, pattern: str) -> None:
    """No tracked or newly-added file may reference the private workspace.

    `--untracked` matters more than it looks. Without it `git grep` searches only
    files already in the index, so a file added by the very change under review
    is invisible — and the check passes vacuously for exactly the content most
    likely to leak. With it, new files are searched too, while ignored files
    (.env, and the planning workspace itself via .git/info/exclude) stay
    excluded, because `--untracked` honours both ignore lists.

    `-I` skips binary files, which cannot carry a readable leak and would
    otherwise produce noise from the fixture data.
    """
    result = subprocess.run(
        ["git", "grep", "--untracked", "-I", "-l", "-E", pattern],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    # git grep exits 1 with no output when nothing matched — the success case.
    if result.returncode == 1 and not result.stdout.strip():
        return
    assert result.returncode in (0, 1), f"git grep failed: {result.stderr}"

    offenders = [line for line in result.stdout.splitlines() if line.strip()]
    assert not offenders, (
        f"{len(offenders)} file(s) reference the private planning workspace "
        f"({name}):\n  " + "\n  ".join(offenders) + "\n\n"
        "These documents are local-only and must never be referenced by tracked "
        "files. Reword the reference rather than adding an exemption — the "
        "pattern is deliberately broader than the leak it hunts, and a false "
        "positive costs one sentence while a missed leak ships the private plan."
    )


@pytest.mark.skipif(not _is_git_repo(), reason="not a git working tree")
def test_the_check_detects_a_planted_reference() -> None:
    """The negative control, without which the check above proves nothing.

    A `git grep` that is silently searching the wrong tree, or an `--untracked`
    that stopped honouring the ignore lists, reports "no matches" for every
    pattern — which is indistinguishable from a clean repository. So a file
    carrying a reference is written into the working tree and the check is
    required to find it.

    The planted string is assembled at runtime from fragments for the same
    reason the patterns are: written out whole, it would be a literal in this
    file and the real check would match it.
    """
    planted = REPO_ROOT / "tests" / "_planted_leak_check.txt"
    marker = "PL" + "AN" + ".md"
    _, pattern = PRIVATE_PATTERNS[1]
    try:
        planted.write_text(f"see {marker} for the rationale\n")
        result = subprocess.run(
            ["git", "grep", "--untracked", "-I", "-l", "-E", pattern],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, "the planted reference was not detected"
        assert "tests/_planted_leak_check.txt" in result.stdout
    finally:
        planted.unlink(missing_ok=True)
