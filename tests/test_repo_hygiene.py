"""Properties of the repository tree itself, rather than of any Python module.

The public tree must not reference the private workspace it was built from, and
this is what keeps a stray reference out of a tracked file. Every pattern below
is split mid-word so this file can never match its own patterns — an exempt file
in a test whose point is "nothing is exempt" would be the hole worth having.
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

    `--untracked` is load-bearing: without it `git grep` searches only the index,
    so a file added by the change under review passes vacuously — and it still
    honours both ignore lists. `-I` skips binaries, which cannot carry a readable
    leak and would only add fixture noise.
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

    A grep searching the wrong tree reports "no matches" for every pattern, which
    is indistinguishable from a clean repository — so a reference is planted and
    the check must find it. The planted string is assembled at runtime, or it
    would be a literal here that the real check matches.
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
