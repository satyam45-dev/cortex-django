"""A minimal .env loader.

Its own module because `test.py` needs it before it imports base: the test
settings derive DATABASE_URL from TEST_DATABASE_URL at module top level. No
dependency for it — the whole job is twenty lines of string handling.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: Path) -> None:
    """Load `path` into os.environ.

    Loading here rather than in the Makefile, so running `manage.py` or `pytest`
    directly does not report every variable missing and read as a broken
    checkout. Real environment variables always win — an exported value is a
    deliberate override — hence `setdefault`, never assignment.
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
