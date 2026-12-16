# Running Cortex locally

From a clean clone to a working agent, on one machine.

## What you need

- **Python 3.13** and [uv](https://docs.astral.sh/uv/)
- **Docker**, for Postgres and Redis
- An **OpenAI API key** — the agent's own key, used by evals and management
  commands. Signed-in users paste their own.
- At least one **source**: a Jira Cloud site, a Notion workspace, or a Gmail
  account. None of them is required to start the server; a source you have not
  connected simply is not there.

## 1. Dependencies and services

```bash
uv sync
docker compose up -d
```

That brings up Postgres with pgvector and Redis on their default ports, and
creates both the development and the test database on first start.

## 2. Configure

```bash
cp .env.example .env
```

`.env.example` documents every variable this backend reads. Four matter before
anything will start:

| Variable | What it is |
|---|---|
| `DJANGO_SECRET_KEY` | Any long random string. There is deliberately no default: a fallback key is one `DEBUG=True` away from forgeable sessions. |
| `DATABASE_URL` | Already correct for the Docker Postgres. |
| `LLM_KEY_ENCRYPTION_SECRET` | 32 bytes, base64 or hex. Every stored credential is sealed with it, so changing it later makes every saved connection undecryptable. |
| `OPENAI_API_KEY` | The server's own key. |

A missing variable is reported with **every** other missing variable at once,
rather than one per restart — first-run setup should not be a guessing loop.

## 3. Migrate

```bash
make migrate
```

This backend shares its database schema with the Go backend. The shared tables
are created by the SQL files in `db/migrations/`, which are copies of the Go
backend's goose migrations. `make migrate` applies them and records them in
goose's own `goose_db_version` table, so a database migrated here is one the Go
backend (or the `goose` CLI) sees as up to date, and the reverse. Only
Django-only tables (`index_jobs` and Django's own) come from Django migrations.

When the Go backend adds a migration, copy the file into `db/migrations/`.
`tests/test_shared_schema.py` fails until the copies match and the models
describe the new schema.

A database created before this change was built from Django's own migrations.
Drop it and run `make migrate` again.

To run the Go backend on the same database, it also needs its job-queue tables,
which come from River's own migrator, not goose. From the Go repository run
`make migrate` there (River and goose both), or after migrating here:
`cd backend && go run ./cmd/rivermigrate --database-url "$DATABASE_URL"`.
This backend ignores those tables.

## 4. Run

Three processes, in three terminals:

```bash
make dev      # the API, on http://localhost:8000
make worker   # the Celery worker: agent runs, crawls and approved writes
make web      # the reference frontend, on http://localhost:3000
```

`make dev` runs **uvicorn**, not `runserver`: the run event stream is an async
view that holds a connection open for the length of a run, and the development
server would buffer it.

`make web` runs the reference Next.js client from `~/Projects/cortex/frontend`
pointed at this backend. This repository ships no frontend of its own — that
client is the contract this API satisfies.

## 5. Sign in

Google sign-in needs an OAuth client with two redirect URIs registered:

```
http://localhost:8000/api/auth/google/callback
http://localhost:8000/api/connections/gmail/callback
```

The first is sign-in. The second is connecting a Gmail account, and it is
separate because connecting a mailbox asks for different permissions than
signing in does.

Set `GOOGLE_OAUTH_CLIENT_ID` and `GOOGLE_OAUTH_CLIENT_SECRET`, and put your
address in `AUTH_ALLOWED_EMAILS` if you want the allowlist on.

## 6. Ask something

Paste your OpenAI key on **Settings**, connect a source on **Connections**, and
ask a question. The trace panel fills as the agent works.

To let it propose writes, turn writes on for one source on **Connections**.
Connecting a source gives Cortex the ability to read it and nothing else; the
ability to change a ticket or send mail as you is granted by that switch and
only by that switch.

For Gmail specifically, sending needs permission the first connection was not
given, so the switch sends you back to Google's consent screen — which will
name sending mail on your behalf.

## The demo workspace

If the `.env` carries the demo Jira, Notion and Gmail credentials, an account
with nothing connected can turn on **Use demo workspace** and ask questions
against a seeded corpus.

Writes are refused there, and twice over: the endpoint says no, and a demo-mode
run is handed a tool set with no write tool in it at all. That workspace is a
real Jira site and a real mailbox belonging to a real person.

## Checks

```bash
make check   # ruff, mypy, migrations-up-to-date, the test suite
make test    # just the tests
```

The test suite needs Postgres running; it creates and drops its own database.
Nothing in it reaches a real Jira, Notion or Gmail — every upstream is a mock
transport, and the model is a scripted fake.

## Seeding and indexing

```bash
make seed    # load the fixtures into Jira, Notion and Gmail
make index   # crawl the configured sources into the vector store
```

`make seed` writes to real upstream systems and asks for confirmation.
`make index` is incremental: a second run over an unchanged corpus embeds
nothing.
