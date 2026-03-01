"""A minimal .env loader.

Its own module rather than a helper inside `base.py`, because `test.py` needs
it *before* it imports base: the test settings derive DATABASE_URL from
TEST_DATABASE_URL, and that read happens at module top level. If the loading
lived in base, the variable would not exist yet at the moment it is read.

No dependency for this. The dependency set is deliberately small, and the
entire job is twenty lines of string handling.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path) -> None:
    """Load `path` into os.environ.

    The Go implementation relies on its Makefile (`-include .env; export`),
    which works right up until somebody runs `manage.py` or `pytest` directly —
    and then the fail-fast loader reports every variable missing, which reads as
    a broken checkout rather than a missing shell export.

    Real environment variables always win: a value already exported is a
    deliberate override (CI, a one-off `DATABASE_URL=... pytest`), and a file on
    disk must not silently replace it. Hence `setdefault`, never assignment.
    """
    if not path.is_file():
        return
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        value = value.strip()
        # Strip one matching pair of surrounding quotes, as a shell would.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)
