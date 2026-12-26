"""The SQL surface's memory history leaves out every version of a key whose newest version
in its namespace is a deletion while the namespace's derived shadow holds the key live: a
keyed write stored in the shadow tombstones the namespace's head, and its earlier versions
would read as the key's history to a user no view lets read the current one. A key whose
namespace head is live, or that the shadow does not hold, reads as before, and the view's
columns do not change. The rule runs on clickhouse-local, as the migration states it and
as the schema dump holds it, under a grant of the namespace, of its org and of the
deployment."""

from __future__ import annotations

from typing import Any

import pytest

from server.core.schema import migrate as mig
from tests.unit import clickhouse_local
from tests.unit.clickhouse_local import CLICKHOUSE, ROOT, ddl, migration, view

needs_clickhouse = pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")

HISTORY = "sql_v1_memory_history"
SOURCES = ("sql_surface_scope", "sql_surface_restricted")


def _schema_view(name: str) -> str:
    """The view as schema.sql has it, under the user running the statement."""
    schema = (ROOT / "schemas" / "schema.sql").read_text()
    head = f"CREATE VIEW IF NOT EXISTS loom.{name}\n"
    return mig.definer_rewrite(head + schema.split(head, 1)[1].split(";\n", 1)[0])


def _migration_view(file: str) -> str:
    """The history view's statement in the migration `file`."""
    (stmt,) = [s for s in migration(file) if f"VIEW loom.{HISTORY}\n" in s]
    return stmt


KEY_RULE = _migration_view("461_sql_history_shadowed_keys.sql")
# What the view reads: the memory tables with the view that fills the history, and the
# SQL surface's sources with the tables they read.
TABLES = [
    *(ddl(t) for t in ("memory", "memory_versions", "sql_access", "namespaces", "code_repos")),
    view("memory_versions_mv"),
    *(_schema_view(v) for v in SOURCES),
    # Who `currentUser()` is inside a definer view: '' on some clickhouse-local releases,
    # the definer on others.
    "CREATE VIEW loom.viewer DEFINER = CURRENT_USER SQL SECURITY DEFINER "
    "AS SELECT currentUser() AS user_name",
]


def _versions(*rows: tuple[str, str, str, str, int, bool]) -> str:
    """The `loom.memory` insert of `rows`, each (namespace, agent, user_id, key, version,
    deleted) in org `o`, which the history view's source records version by version."""
    values = ", ".join(
        f"('o', '{ns}', '{agent}', '{user}', '-', '{key}', '{key} v{v}', {v}, "
        + ("'2026-01-02 00:00:00', 'tombstoned')" if deleted else "NULL, 'active')")
        for ns, agent, user, key, v, deleted in rows
    )
    return (
        "INSERT INTO loom.memory (org, namespace, agent, user_id, session_id, memory_key, "
        f"value, version, tombstoned_at, status) VALUES {values}"
    )


# A labelled revision: the namespace's head tombstoned, the current version in the shadow.
MOVED = [("eng", "a", "-", "moved", 1, False), ("eng~derived", "a", "-", "moved", 2, False)]
MOVED += [("eng", "a", "-", "moved", 3, True)]
# A row kept for x beside the shared row: the shared head stays live, whichever user it has;
# and a key written again in `eng` after its deletion.
KEPT = [("eng", "a", "-", "kept", 1, False), ("eng~derived", "a", "x", "kept", 2, False)]
KEPT += [("eng", "a", "x", "own", 1, False), ("eng~derived", "a", "x", "own", 2, False)]
KEPT += [("eng", "a", "-", "again", 1, False), ("eng", "a", "-", "again", 2, True)]
KEPT += [("eng~derived", "a", "-", "again", 3, False), ("eng", "a", "-", "again", 4, False)]
# The same key under another agent, a deleted key the shadow does not hold, a plain key,
# and a key moved into another namespace's shadow, which leaves `eng`'s alone.
OTHERS = [("eng", "b", "-", "moved", 1, False), ("eng", "a", "-", "gone", 1, False)]
OTHERS += [("eng", "a", "-", "gone", 2, True), ("eng", "a", "-", "plain", 1, False)]
OTHERS += [
    ("eng", "a", "-", "elsewhere", 1, False),
    ("ops~derived", "a", "-", "elsewhere", 2, False),
]
SHOWN = [
    ("a", "-", "again", 1),
    ("a", "-", "again", 2),
    ("a", "-", "again", 4),
    ("a", "-", "elsewhere", 1),
    ("a", "-", "gone", 1),
    ("a", "-", "gone", 2),
    ("a", "-", "kept", 1),
    ("b", "-", "moved", 1),
    ("a", "x", "own", 1),
    ("a", "-", "plain", 1),
]


def _history(statement: str, grant: tuple[str, str]) -> list[tuple[Any, ...]]:
    """`eng`'s rows of the history view `statement` for a user granted `grant`."""
    org, namespace = grant
    rows = clickhouse_local.run(
        [
            *TABLES,
            statement,
            "INSERT INTO loom.sql_access (user_name, org, namespace, granted) "
            f"SELECT user_name, '{org}', '{namespace}', true FROM loom.viewer",
            _versions(*MOVED, *KEPT, *OTHERS),
        ],
        f"SELECT agent, user_id, memory_key, version FROM loom.{HISTORY} "
        "WHERE namespace = 'eng' ORDER BY memory_key, agent, user_id, version",
    )
    return [tuple(r.values()) for r in rows]


@needs_clickhouse
@pytest.mark.parametrize("grant", [("o", "eng"), ("o", "*"), ("*", "*")])
@pytest.mark.parametrize("source", ["migration", "schema"])
def test_a_key_whose_head_is_in_the_shadow_shows_no_version(
    grant: tuple[str, str], source: str
) -> None:
    statement = KEY_RULE if source == "migration" else _schema_view(HISTORY)
    assert _history(statement, grant) == SHOWN


@needs_clickhouse
def test_the_view_before_shows_the_moved_keys_versions() -> None:
    """The view as the migration before left it, on the same rows: the case above tells
    the rule's absence."""
    before = _migration_view("360_sql_views_leave_out_shadows.sql")
    moved = [("a", "-", "moved", 1), ("a", "-", "moved", 3)]
    in_order = sorted([*SHOWN, *moved], key=lambda r: (r[2], r[0], r[1], r[3]))
    assert _history(before, ("o", "eng")) == in_order


@needs_clickhouse
def test_the_columns_are_those_of_the_view_before() -> None:
    before = _migration_view("360_sql_views_leave_out_shadows.sql")
    rows = clickhouse_local.run(
        [*TABLES, KEY_RULE, before.replace(f"loom.{HISTORY}", "loom.before", 1)],
        "SELECT table, groupArray((name, type)) AS columns FROM "
        "(SELECT table, name, type FROM system.columns WHERE database = 'loom' "
        f"AND table IN ('{HISTORY}', 'before') ORDER BY table, position) GROUP BY table",
    )
    columns = {r["table"]: r["columns"] for r in rows}
    assert columns["before"] and columns[HISTORY] == columns["before"]
