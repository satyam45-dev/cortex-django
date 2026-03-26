"""Task names and queue names, in one place.

Names are constants rather than string literals at each call site because the
enqueue side and the worker side are in different modules and are only ever
joined by string equality: a typo on either side produces a message no worker
will ever accept, and nothing fails until a run silently never starts.

The queue split mirrors the Go build's River queues, and it is the design rather
than packaging:

* `agent_runs` — a run occupies its worker for tens of seconds and a dozen paid
  LLM calls.
* `index_source` — a full crawl makes hundreds of API calls and can run for
  minutes. Sharing a queue would let one reindex stall the runs a user is
  watching.
* `write_actions` — a write is one HTTP request, and it is the one place in this
  system where latency is felt by a person who is sitting there watching.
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
