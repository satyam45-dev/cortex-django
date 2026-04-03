"""Task names and queue names, in one place.

Constants rather than literals because the enqueue and worker sides are joined
only by string equality, and a typo fails as a run that silently never starts.
The three queues are separated by how long they hold a worker: a run is tens of
seconds of paid calls, a crawl is minutes, and a write is one request somebody
is sitting and waiting for.
"""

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
