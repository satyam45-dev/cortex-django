# Cortex — one image, two entry points.
#
# The API and the worker run the same image with different commands, which is
# what keeps them in lockstep: a task and the handler that queues it are always
# the same build, so a renamed task name cannot be half-deployed.

FROM python:3.13-slim AS base

# uv reads pyproject.toml and uv.lock and installs exactly what the lock pins.
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # Copy rather than symlink into the venv, so the layer is self-contained.
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# The dependency layer is separate from the source layer, so a code change does
# not reinstall psycopg and the OpenAI SDK.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY manage.py ./
COPY config ./config
COPY cortex ./cortex
COPY evals ./evals
RUN uv sync --frozen --no-dev

# Non-root: the process reads credentials out of the environment and talks to
# three upstreams, so it has no business owning its own filesystem.
RUN useradd --create-home --uid 10001 cortex && chown -R cortex:cortex /app
USER cortex

EXPOSE 8000

# uvicorn, not runserver: the event stream is an async view holding a
# connection open for the length of a run.
CMD ["sh", "-c", "uvicorn config.asgi:application --host 0.0.0.0 --port ${PORT:-8000}"]
