"""Task names and queue names, in one place."""

from __future__ import annotations

AGENT_RUN_QUEUE = "agent_runs"
INDEX_SOURCE_QUEUE = "index_source"
WRITE_ACTION_QUEUE = "write_actions"

AGENT_RUN_TASK = "cortex.agent_run"
REAP_PENDING_RUNS_TASK = "cortex.reap_pending_runs"
INDEX_SOURCE_TASK = "cortex.index_source"
EXECUTE_WRITE_TASK = "cortex.execute_write"
EXPIRE_ACTIONS_TASK = "cortex.expire_actions"
RESUME_RUN_TASK = "cortex.resume_run"
