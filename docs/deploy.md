# Deploying Cortex

Three pieces: the API and its worker on Render, Postgres on Neon, and the
reference frontend on Vercel.

## What it costs, and why

Render has **no free background-worker instance type**. Cortex needs a process
that is not serving HTTP — agent runs take tens of seconds and a dozen paid
model calls, a source crawl runs for minutes, and an approved write must go out
while somebody is watching — so `render.yaml` declares a paid worker. That is
one line and roughly $7 a month, and it is the honest price of keeping Celery.

The alternative is to move the queue into Postgres, which the enqueue side is
already shaped for: the API layer talks to an `Enqueuer` protocol and never
imports Celery, so a Postgres-backed implementation is a new class and one line
of wiring. The handler tests, which use a fake, would not change at all. It
would also remove both sweeps that exist only because the broker is a different
system from the database — the reaper for runs that were committed but never
queued, and the one for approvals that were committed but never executed.

Do **not** point `CELERY_BROKER_URL` at a metered Redis. A Celery worker sits on
a blocking pop that it re-issues continuously, so an *idle* worker exhausts a
per-command free tier.

## 1. Postgres

Create a Neon project and enable pgvector:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Take the pooled connection string — this is what `DATABASE_URL` becomes.

## 2. Redis

Any provider with persistence. Queue rows must survive the free web service
spinning down after fifteen minutes of no traffic; a broker that forgets on
restart would lose whatever was queued at the time.

## 3. Render

Point a Blueprint at `render.yaml`. It declares the web service and the worker
from the same Dockerfile, which is what keeps them in lockstep: a task and the
handler that queues it are always the same build.

Set the secrets marked `sync: false` in the dashboard:

| Variable | Notes |
|---|---|
| `DATABASE_URL` | Neon's pooled URL. |
| `CELERY_BROKER_URL` | The Redis URL. |
| `DJANGO_ALLOWED_HOSTS` | **Must include the Render hostname.** Without it the health check fails and reads as "the service never started" rather than as a rejected Host header. |
| `FRONTEND_ORIGIN` | The exact Vercel origin. One origin, no wildcard — this grant is half of the CSRF defence and it works only because it is exact. |
| `API_PUBLIC_URL` | This service's own public origin. Both Google redirect URIs are built from it. |
| `LLM_KEY_ENCRYPTION_SECRET` | 32 bytes. Rotating it makes every stored connection and pasted key undecryptable, so set it once and keep it. |
| `GOOGLE_OAUTH_CLIENT_ID` / `_SECRET` | See below. |
| `OPENAI_API_KEY` | The server's own key, for evals and management commands. |

`SESSION_COOKIE_SECURE` and `SESSION_COOKIE_CROSS_SITE` are both `true` in the
blueprint and must stay that way. The frontend is on Vercel and the API is not,
so the session cookie is sent cross-site: a `Lax` cookie is simply never sent on
those requests, and `SameSite=None` requires `Secure`. The two move together,
and the production settings module refuses to start if they disagree.

Migrations run as the pre-deploy command, before the new instance takes traffic.

## 4. Google OAuth

Register **both** redirect URIs against the deployed origin:

```
https://<app>.onrender.com/api/auth/google/callback
https://<app>.onrender.com/api/connections/gmail/callback
```

Both, and not one: signing in and connecting a mailbox ask for different
permissions, so they are different flows with different callbacks. Missing the
second presents as "connecting Gmail is broken" long after sign-in works.

Keep the local URIs registered too, so development keeps working.

## 5. Vercel

Deploy the reference frontend from `~/Projects/cortex/frontend` with:

```
NEXT_PUBLIC_API_URL=https://<app>.onrender.com
```

Then set `FRONTEND_ORIGIN` on Render to the Vercel origin and redeploy, so the
two agree about each other.

## 6. Check it

```bash
curl -s https://<app>.onrender.com/healthz
# {"status":"ok"}
```

Then sign in, paste a key, connect a source, ask a question, and watch the trace
stream. The end-to-end proof is an approval: ask for a write, watch the run
pause with the card on screen, approve it, and watch the run pick back up and
say what happened.

## Size

The image is around 575 MB and the ASGI application imports in about 65 MB of
resident memory, which leaves room under a 512 MB instance for the request
handling on top.

## Cold starts

The free web service spins down after fifteen minutes of no traffic and takes
some seconds to come back. Nothing is lost: queued work is rows in Redis and
Postgres, and a paused run's entire state is in Postgres, so a decision taken
while the service was asleep is picked up when it wakes.

## Operating it

- **The audit list** (`GET /api/actions`) is the record of every write ever
  proposed, with what was proposed beside what was approved. It is read-only by
  design: an executed write cannot be undone from here or anywhere else, which
  is exactly why the record is complete.
- **The operator token** (`AUTH_API_TOKEN`) drives management operations. It
  cannot approve or decline a write, and cannot switch writes on for a source —
  those need a person, checked separately from being an admin.
- **The hourly sweep** retires proposals nobody decided and releases the runs
  waiting on them. A run that has been waiting longer than `ACTION_TTL` will
  answer with what it has, saying the write was never approved.
