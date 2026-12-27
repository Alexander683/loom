"""`server/operations/per_item_census.py`: every surface that can serve per-item content
is classified under one rule, and each keeps to it.

The ops come from the registry, the views from `schemas/schema.sql`, the client commands
from the census's table (whose sources `test_publication_commands.py` scans), and the
reads an earlier release's clients make on their own from
`tests/fixtures/previous_release.json`, which `make previous-release` reads from the
release tag's tree. A content op without a class, a view left unclassified or one that
emits rows through a row policy without the predicate, a command read that is neither a
bulk read sent `false` nor a rendered block, a webhook that announces a labelled row, and
an earlier automatic read that can serve a labelled row and is not on the earlier-client
list each fail."""

from __future__ import annotations

import importlib
import json
import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from server.core import pg
from server.core.per_item_scope import CensusClass
from server.core.schema.mode_views import MODE_VIEWS
from server.memory.app import graph_holders
from server.memory.app import webhooks as memory_webhooks
from server.memory.domain.webhook_events import EVENT_TYPES
from server.memory.store import webhooks as webhook_store
from server.operations import content, per_item_census
from server.operations.per_item_census import (
    CLIENT_COMMANDS,
    EARLIER_AUTOMATIC_READS,
    EARLIER_READS_WITHOUT_ROWS,
    OPERATOR_COMMANDS,
    VIEW_PREDICATE,
    VIEWS,
    WEBHOOKS,
    Surface,
)
from server.operations.registry import OPERATIONS_BY_NAME
from server.tasks.app import per_item as task_per_item

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = (ROOT / "schemas" / "schema.sql").read_text()
_VIEW = re.compile(r"CREATE VIEW IF NOT EXISTS loom\.(sql_v1_\w+)\n(.*?);\n", re.S)
# A column through which a view can emit a memory row, a version, a conversation turn or
# a memory key.
ROW_COLUMNS = frozenset({"memory_key", "memory_id", "value", "content", "msg_id"})
_CLAUSE_END = re.compile(r"(GROUP BY|HAVING|ORDER BY|UNION ALL|SETTINGS|LIMIT)\b")


def _views() -> dict[str, str]:
    return {m[1]: m[2] for m in _VIEW.finditer(SCHEMA)}


def _columns(view: str) -> set[str]:
    """The names in a dumped view's column list."""
    head = view.split("\nAS ", 1)[0]
    return set(re.findall(r"^\s+`(\w+)` ", head, re.M))


def _where_clauses(sql: str) -> Iterator[str]:
    """Each WHERE clause of `sql`, to the end of its own query: the closing parenthesis
    of its subquery, or a GROUP BY, HAVING, ORDER BY, UNION ALL, SETTINGS or LIMIT at its
    depth. A quoted string is skipped whole."""
    for match in re.finditer(r"\bWHERE\b", sql):
        depth, i = 0, match.end()
        while i < len(sql):
            c = sql[i]
            if c == "'":
                i = sql.index("'", i + 1)
            elif c == "(":
                depth += 1
            elif c == ")":
                if not depth:
                    break
                depth -= 1
            elif not depth and not sql[i - 1].isalnum() and _CLAUSE_END.match(sql, i):
                break
            i += 1
        yield sql[match.end() : i]


def _row_policies(sql: str) -> list[str]:
    """The view's row policies: each WHERE that keeps the namespaces its user was granted
    and leaves out the restricted ones."""
    return [w for w in _where_clauses(sql) if re.search(r"FROM\s+restricted\b", w)]


def _without_predicate(sql: str) -> list[str]:
    flat = " ".join(VIEW_PREDICATE.split())
    return [w for w in _row_policies(sql) if flat not in " ".join(w.split())]


# --- ops --------------------------------------------------------------------------------


def test_every_op_that_answers_content_has_a_class(monkeypatch: pytest.MonkeyPatch) -> None:
    assert per_item_census.complete()
    # The same op without its class: the census is not complete.
    census = {name: cls for name, cls in content.CENSUS.items() if name != "memory.get"}
    monkeypatch.setattr(content, "CENSUS", census)
    assert OPERATIONS_BY_NAME["memory.get"].returns_content
    assert not per_item_census.complete()


# --- views ------------------------------------------------------------------------------


def test_every_view_of_the_sql_surface_is_classified() -> None:
    assert sorted(_views()) == sorted(VIEWS)


@pytest.mark.parametrize("name", sorted(VIEWS))
def test_a_view_is_classified_by_the_columns_it_emits(name: str) -> None:
    emits = bool(_columns(_views()[name]) & ROW_COLUMNS)
    assert emits == (VIEWS[name] == "emits_rows"), sorted(_columns(_views()[name]))


@pytest.mark.parametrize("name", sorted(n for n, kind in VIEWS.items() if kind == "emits_rows"))
def test_every_row_policy_of_a_view_that_emits_rows_carries_the_predicate(name: str) -> None:
    view = _views()[name]
    assert _row_policies(view), "no row policy found"
    assert _without_predicate(view) == []


@pytest.mark.parametrize("name", sorted(MODE_VIEWS))
def test_a_storage_modes_variant_carries_the_predicate_too(name: str) -> None:
    assert VIEWS[name] == "emits_rows"
    select = MODE_VIEWS[name].select
    assert _row_policies(select)
    assert _without_predicate(select) == []


def test_a_row_policy_without_the_predicate_is_found() -> None:
    view = _views()["sql_v1_memories"]
    assert f" AND ({VIEW_PREDICATE})" in view
    assert len(_without_predicate(view.replace(f" AND ({VIEW_PREDICATE})", ""))) == 1


# --- client and operator commands, webhooks ---------------------------------------------


@pytest.mark.parametrize("command", CLIENT_COMMANDS, ids=lambda c: c.source)
def test_a_client_commands_reads_are_bulk_reads_sent_false_or_rendered_blocks(
    command: per_item_census.Command,
) -> None:
    allowed = {CensusClass.BULK: False, CensusClass.RENDERED: None}
    classes = {op: content.CENSUS.get(op) for op in command.reads}
    assert all(cls in allowed for cls in classes.values()), classes
    assert {op: allowed[cls] for op, cls in classes.items() if cls is not None} == command.reads


def test_the_export_lists_every_read_it_makes() -> None:
    export = next(c for c in CLIENT_COMMANDS if c.command == "loom export")
    assert set(export.reads) == {
        "memory.bulk_get",
        "memory.export_evidence",
        "memory.keys",
        "memory.list",
    }


@pytest.mark.parametrize("surface", [*OPERATOR_COMMANDS, *WEBHOOKS], ids=lambda s: s.name)
def test_each_surface_names_the_function_that_keeps_its_rule(surface: Surface) -> None:
    module, _, name = surface.where.partition(":")
    assert callable(getattr(importlib.import_module(module), name))
    assert surface.reason


def test_the_entity_graph_takes_nothing_from_a_labelled_row() -> None:
    assert not graph_holders.derives_graph({"label_set_id": 7})
    assert graph_holders.derives_graph({"label_set_id": 0})


async def test_a_change_in_a_derived_shadow_raises_no_memory_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hooks = {
        ("acme", ns): (memory_webhooks.Subscription("wh1", frozenset(EVENT_TYPES)),)
        for ns in ("chat", "chat~derived")
    }
    inserted: list[dict[str, Any]] = []

    async def fresh() -> memory_webhooks.Registry:
        return hooks

    async def insert_outbox(rows: list[dict[str, Any]]) -> None:
        inserted.extend(rows)

    monkeypatch.setattr(pg, "enabled", lambda: False)
    monkeypatch.setattr(memory_webhooks, "_fresh_hooks", fresh)
    monkeypatch.setattr(webhook_store, "insert_outbox", insert_outbox)

    def change(namespace: str) -> dict[str, Any]:
        identity = {"org": "acme", "namespace": namespace, "agent": "bot", "user_id": "u1"}
        return {**identity, "session_id": "s1", "memory_key": "k", "memory_id": "m1", "version": 2}

    assert not await memory_webhooks.announce([("memory.written", change("chat~derived"))])
    assert inserted == []
    assert await memory_webhooks.announce([("memory.written", change("chat"))])
    assert [row["namespace"] for row in inserted] == ["chat"]


async def test_the_task_webhook_sends_no_labelled_line(monkeypatch: pytest.MonkeyPatch) -> None:
    labelled_task, plain_task, kept_task = (str(uuid.uuid4()) for _ in range(3))

    async def task_line_sets(org: str, pairs: Any, **_: Any) -> dict[str, int]:
        # The labelled task's row carries a labelled line too.
        return {labelled_task: 9}

    monkeypatch.setattr(task_per_item.repo, "task_line_sets", task_line_sets)
    events = [
        {"inbox": "ops", "task_id": labelled_task, "item_set_id": 9, "kept_person": ""},
        {"inbox": "ops", "task_id": labelled_task, "item_set_id": 0, "kept_person": ""},
        {"inbox": "ops", "task_id": plain_task, "item_set_id": 9, "kept_person": ""},
        {"inbox": "ops", "task_id": plain_task, "item_set_id": 0, "kept_person": ""},
        {"inbox": "ops", "task_id": kept_task, "item_set_id": 9, "kept_person": "ana"},
    ]
    kept = await task_per_item.unlabelled("acme", events)
    assert [(e["task_id"], e["item_set_id"]) for e in kept] == [(plain_task, 0), (kept_task, 9)]


# --- earlier releases' automatic reads --------------------------------------------------

PREVIOUS = json.loads((ROOT / "tests/fixtures/previous_release.json").read_text())["reads"]


def test_every_read_an_earlier_release_makes_on_its_own_is_on_the_earlier_list() -> None:
    """A read an earlier release's stores, sessions, recall callbacks or hooks make on
    their own, of the class that serves what the caller's check admits when the call does
    not ask, is on the list that serves such a client only its own per-item rows, unless
    it serves no row a label or a kept entry can carry. A bulk or recall read serves no
    item unless asked, whoever calls it, and an op with no class answers no content."""
    reads = {op for op in PREVIOUS["ops"] if content.CENSUS.get(op) is CensusClass.READ}
    missing = reads - EARLIER_AUTOMATIC_READS - set(EARLIER_READS_WITHOUT_ROWS)
    assert sorted(missing) == []


def test_each_read_without_rows_is_an_earlier_read_and_says_why() -> None:
    assert set(EARLIER_READS_WITHOUT_ROWS) <= set(PREVIOUS["ops"])
    assert not set(EARLIER_READS_WITHOUT_ROWS) & EARLIER_AUTOMATIC_READS
    for op, why in EARLIER_READS_WITHOUT_ROWS.items():
        assert content.CENSUS.get(op) is CensusClass.READ and why, op


def test_the_reads_come_from_a_release_tag() -> None:
    assert re.fullmatch(r"v\d+\.\d+\.\d+", PREVIOUS["tag"])
    assert PREVIOUS["ops"] == sorted(set(PREVIOUS["ops"]))
