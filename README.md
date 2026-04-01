# Cortex

An agent that answers questions about your work by reading your Jira, your
Notion and your mail — showing its working — and that can propose a write only a
person can cause to happen.

Django + Django Ninja on ASGI, Postgres with pgvector, Celery. It is
wire-compatible with a Go implementation of the same system: the same frontend
runs against either backend by repointing one environment variable.

- [Running it locally](docs/setup.md)
- [Deploying it](docs/deploy.md)

## What it does

Ask a question. The agent picks its own tools, follows what it finds across
sources, and answers with citations you can click through to the issue, page or
message the claim came from. A trace panel streams every step while it works:
each call, each observation, each decision.

When the question asks for something to *happen* — reply to that message, file
that ticket, move that issue — the agent does not do it. It writes down the
exact request and stops.

## The approval gate

This is the part worth reading about.

**A write tool never writes.** Its `execute` validates the request against the
live system and returns a proposal — the complete, final call it *would* make.
The loop records it, tells the model plainly that nothing has happened, and
pauses. A person reads the request field by field, edits it if they want, and
approves or declines. Only then does a separate task perform it.

That split is structural rather than a matter of discipline. The agent loop is
handed a registry of tools, and the code that actually performs a write lives in
modules the loop has no import path to. There is no code path from an agent
iteration to an upstream mutation, so no amount of prompt injection can produce
one.

The reason is not caution for its own sake. Everything the agent reads is text
somebody else wrote: anyone who can file a ticket or email the mailbox can put
instructions in its transcript. Fencing untrusted content lets the model
*notice* that; it cannot stop a model that has been talked into acting. Putting
a person between deciding to write and writing means a comment on a ticket can
never become an email sent from your address.

Three more properties fall out of the same design:

- **A write happens at most once.** Every status change is a conditional update
  guarded on the expected current status, so two concurrent approvals resolve to
  one and a retried job finds the row already claimed and sends nothing.
- **Waiting is free.** A paused run holds no connection and no worker. Its whole
  state is in Postgres, and the decision — in a minute or in six hours — starts
  a fresh task that rebuilds the conversation from the run's own event log.
- **Only a person decides.** The operator API token is refused on approve, on
  decline, and on switching writes on for a source. Being an admin is not the
  point; being a person is.

## How an answer is built

The loop asks the model, runs the tools it asks for, hands back the results, and
repeats until it answers. Everything interesting is the failure handling around
that: an unknown tool, arguments that do not match the schema, a tool that times
out, the same call twice, a result too large for the context — none of them ends
a run. Each becomes an observation the model reads and can recover from, because
a crash loses the whole investigation and the money already spent on it.

Every step is appended to a durable event log, and that log is complete enough to
rebuild the exact conversation the model saw. That is not a nicety: resuming a
paused run *is* replaying one, and a test asserts that a transcript rebuilt from
the log alone equals the one the loop actually used, message for message.

## Bring your own key, and your own sources

Every run is billed to the key its owner pasted, and answers from the sources
that owner connected. A user with their own Jira sees only their own Jira — the
demo corpus never leaks into an answer about real data, and vice versa.

## Measuring it

`make eval` runs a committed set of questions with known answers through the
real agent and grades five metrics: correctness, faithfulness, citation sources,
citation support and efficiency. Three are judged by a model against a strict
verdict contract, two are mechanical. A judge call that *fails* is counted as a
grading error and excluded from the pass rates rather than recorded as a quality
regression.

## Layout

| Path | What is in it |
|---|---|
| `cortex/agent/` | The loop, the event log, the transcript rebuild, pause and resume |
| `cortex/tools/` | The tool contract and the per-source clients, read tools and write tools |
| `cortex/actions/` | The write lifecycle: statuses, transitions, the idempotency key |
| `cortex/api/` | The HTTP surface. It never imports the queue |
| `cortex/tasks/` | The Celery tasks, which hold no logic worth testing without a broker |
| `cortex/eval/` | The evaluation harness |
| `docs/contract/` | A frozen copy of the client this API must satisfy |
