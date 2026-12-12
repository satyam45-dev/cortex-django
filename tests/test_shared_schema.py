"""The models describe the schema the Go backend owns, and nothing else."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from django.db import connection, models
from django.db.models.fields.related import ForeignKey

from cortex.sharedschema import MIGRATIONS_DIR, apply_shared_schema, migration_files, up_section

pytestmark = pytest.mark.django_db

GO_MIGRATIONS = Path(os.environ.get("CORTEX_GO_DIR", "~/Projects/cortex")).expanduser() / (
    "backend/db/migrations"
)
DJANGO_ONLY = {"index_jobs"}
NOT_MODELLED = {"goose_db_version"}

# Model internal type -> the Postgres udt_name it must sit on.
UDT = {
    "UUIDField": "uuid",
    "TextField": "text",
    "BooleanField": "bool",
    "IntegerField": "int4",
    "DateTimeField": "timestamptz",
    "JSONField": "jsonb",
    "BinaryField": "bytea",
    "ArrayField": "_text",
    "VectorField": "vector",
    "ForeignKey": "uuid",
    "OneToOneField": "uuid",
}
ON_DELETE = {models.CASCADE: "c", models.SET_NULL: "n", models.PROTECT: "r", models.DO_NOTHING: "a"}


def shared_models() -> list[type[models.Model]]:
    from django.apps import apps

    return [
        m for m in apps.get_app_config("cortex").get_models() if m._meta.db_table not in DJANGO_ONLY
    ]


def live_columns(table: str) -> dict[str, tuple[str, bool]]:
    with connection.cursor() as cur:
        cur.execute(
            "SELECT column_name, udt_name, is_nullable = 'YES' FROM information_schema.columns "
            "WHERE table_schema = 'public' AND table_name = %s",
            [table],
        )
        return {name: (udt, nullable) for name, udt, nullable in cur.fetchall()}


def live_foreign_keys(table: str) -> dict[str, tuple[str, str]]:
    """column -> (referenced table, confdeltype)."""
    with connection.cursor() as cur:
        cur.execute(
            "SELECT a.attname, c.confrelid::regclass::text, c.confdeltype "
            "FROM pg_constraint c JOIN pg_attribute a "
            "  ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1] "
            "WHERE c.contype = 'f' AND c.conrelid = %s::regclass",
            [table],
        )
        return {col: (ref, deltype) for col, ref, deltype in cur.fetchall()}


@pytest.mark.parametrize("model", shared_models(), ids=lambda m: m._meta.db_table)
def test_model_columns_match_the_shared_table(model: type[models.Model]) -> None:
    table = model._meta.db_table
    live = live_columns(table)
    assert live, f"{table} does not exist in the shared schema"

    fields = {f.column: f for f in model._meta.concrete_fields}
    assert set(fields) == set(live), f"{table}: model and table columns differ"

    for column, field in fields.items():
        udt, nullable = live[column]
        assert UDT[field.get_internal_type()] == udt, f"{table}.{column} type"
        assert field.null == nullable, f"{table}.{column} nullability"


@pytest.mark.parametrize("model", shared_models(), ids=lambda m: m._meta.db_table)
def test_foreign_keys_delete_the_way_the_database_does(model: type[models.Model]) -> None:
    """Django cascades in Python, the database in SQL. If they disagree, a delete
    behaves differently depending on which backend performs it."""
    table = model._meta.db_table
    live = live_foreign_keys(table)
    fks = {f.column: f for f in model._meta.concrete_fields if isinstance(f, ForeignKey)}
    assert set(fks) == set(live), f"{table}: foreign keys differ"
    for column, field in fks.items():
        ref, deltype = live[column]
        assert field.related_model._meta.db_table == ref, f"{table}.{column} target"
        assert ON_DELETE[field.remote_field.on_delete] == deltype, f"{table}.{column} on_delete"


def test_every_shared_table_has_a_model() -> None:
    with connection.cursor() as cur:
        cur.execute(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public' "
            "AND tablename NOT LIKE 'django_%%'"
        )
        tables = {row[0] for row in cur.fetchall()}
    modelled = {m._meta.db_table for m in shared_models()} | DJANGO_ONLY
    assert tables - NOT_MODELLED == modelled


def test_the_database_is_at_the_newest_goose_version() -> None:
    newest = migration_files()[-1][0]
    with connection.cursor() as cur:
        cur.execute("SELECT max(version_id) FROM goose_db_version WHERE is_applied")
        assert cur.fetchone()[0] == newest


def test_applying_again_changes_nothing() -> None:
    assert apply_shared_schema(connection) == []


def test_every_migration_has_an_up_section() -> None:
    for _, path in migration_files():
        assert up_section(path.read_text()).strip(), path.name


@pytest.mark.skipif(not GO_MIGRATIONS.is_dir(), reason="Go repository not checked out")
def test_vendored_migrations_are_identical_to_the_go_backends() -> None:
    """One schema, two copies: a migration added in Go must be copied here, or the
    backends stop agreeing about the database."""
    ours = {p.name: p.read_bytes() for p in MIGRATIONS_DIR.glob("*.sql")}
    theirs = {p.name: p.read_bytes() for p in GO_MIGRATIONS.glob("*.sql")}
    assert ours == theirs


@pytest.mark.skipif(shutil.which("goose") is None, reason="goose CLI not installed")
def test_goose_reads_the_version_this_applier_recorded() -> None:
    """The point of mirroring goose's bookkeeping: its own CLI must see the
    database as fully migrated, with nothing pending."""
    s = connection.settings_dict
    dsn = (
        f"host={s['HOST']} port={s['PORT']} user={s['USER']} password={s['PASSWORD']} "
        f"dbname={s['NAME']} sslmode=disable"
    )
    out = subprocess.run(
        ["goose", "-dir", str(MIGRATIONS_DIR), "postgres", dsn, "status"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Pending" not in out.stdout + out.stderr
