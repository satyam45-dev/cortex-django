-include .env
export

PORT ?= 8000
WEB_PORT ?= 3000
# This repo ships no frontend. `make web` runs the reference one, which lives
# in the Go repo, pointed at this backend.
FRONTEND_DIR ?= $(HOME)/Projects/cortex/frontend

.PHONY: help dev worker web migrate makemigrations shell test check lint fmt types seed eval index install

help: ## list targets
	@grep -hE '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## install dependencies
	uv sync

# uvicorn, NOT `manage.py runserver`. The SSE endpoint is an async view holding
# a connection open for the length of a run; under WSGI that is a blocked
# worker thread per viewer, and Django's dev server would buffer the stream.
dev: ## run the API server (ASGI)
	uv run uvicorn config.asgi:application --reload --port $(PORT)

worker: ## run the Celery worker
	uv run celery -A config worker -l info

# PORT is overridden explicitly: this Makefile exports .env, where PORT is the
# BACKEND's port — and `next dev` also honours PORT, so without the override
# the frontend tries to bind the backend's address and dies with EADDRINUSE.
web: ## run the reference frontend (from the Go repo) against this backend
	cd $(FRONTEND_DIR) && PORT=$(WEB_PORT) NEXT_PUBLIC_API_URL=http://localhost:$(PORT) npm run dev

migrate: ## apply database migrations
	uv run python manage.py migrate

makemigrations: ## generate migrations from model changes
	uv run python manage.py makemigrations

shell: ## Django shell
	uv run python manage.py shell

test: ## run the test suite
	uv run pytest

lint: ## ruff check + format check
	uv run ruff check .
	uv run ruff format --check .

fmt: ## ruff format
	uv run ruff format .

types: ## mypy
	uv run mypy cortex/

# The full gate — the same one the pre-commit hook runs.
check: lint types ## lint + types + migrations-up-to-date + tests
	uv run python manage.py makemigrations --check --dry-run
	uv run pytest

seed: ## load the fixtures into Jira, Notion and Gmail
	uv run python manage.py seed --confirm

eval: ## run the evaluation suite
	uv run python manage.py eval $(EVAL_FLAGS)

# The Content-Type header is required, not decorative: the endpoint rejects a
# request without it, which is what forces a browser to preflight it and stops
# any page you happen to be visiting from queueing crawls at your local server.
index: ## trigger reindexing of all sources into the vector store
	curl -sS -f -X POST -H 'Content-Type: application/json' \
		-H "Authorization: Bearer $(AUTH_API_TOKEN)" \
		-d '{}' localhost:$(PORT)/api/admin/index
