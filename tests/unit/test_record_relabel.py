"""The one-time relabel of the record heads under the Postgres authority
(server/memory/workers/record_relabel.py, `records_boot.relabel_page`): the walk waits
until every live process publishes record labels, walks the heads page by page from the
cursor its record holds, marks the record passed when no head is left, and then reads
nothing; a page sends again only the heads of its own that the projection shows at their
version with other label columns than their writer's row, skips an org that takes no work,
and holds at its cursor while the cell gate is shut. The statements run against both stores
in tests/integration/test_records_writers_pg.py."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

import pytest

from server.auth import machines
from server.core import mode_steps, org_registry, pg
from server.memory.app import records_boot
from server.memory.store import pg_records, records_copy
from server.memory.workers import record_relabel
from server.workers import pass_context

AT = datetime(2026, 3, 1, 12, 0, 0)
START = list(records_copy.HEADS_START)
_LABEL = {
    "input_namespaces": [],
    "label_set_id": 0,
    "reach_removed": ["hr#3:default_label"],
    "derived_from_run": "",
}


class _Walk:
    """The walk's record, the fleet's answer and the pages `relabel_page` answers in turn,
    with what the worker read and wrote."""

    def __init__(self, pages: list[records_boot.RelabelPage], *, fleet: bool = True) -> None:
        self.cursor: Any = None
        self.passed = False
        self.fleet = fleet
        self.pages = pages
        self.reads: list[list[str]] = []
        self.records: list[Any] = []
        self.calls: list[str] = []

    async def recorded(self, step: str) -> tuple[Any, bool]:
        assert step == records_boot.RELABEL_STEP
        self.calls.append("recorded")
        return self.cursor, self.passed

    async def advance(self, step: str, cursor: Any) -> None:
        self.records.append(cursor)
        self.cursor = cursor

    async def mark_passed(self, step: str) -> None:
        self.records.append("passed")
        self.cursor, self.passed = None, True

    async def fleet_at(self, ch: Any, migration: int) -> bool:
        assert migration == records_boot.RECORD_LABELS_MIGRATION
        self.calls.append("fleet")
        return self.fleet

    async def page(self, after: list[str], refused: Any, *, ch: Any) -> Any:
        self.reads.append(list(after))
        page = self.pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return page


@pytest.fixture
def walk(monkeypatch: pytest.MonkeyPatch) -> Any:
    def make(pages: list[Any], *, fleet: bool = True) -> _Walk:
        state = _Walk(pages, fleet=fleet)
        monkeypatch.setattr(record_relabel, "_passed", False)
        monkeypatch.setattr(record_relabel, "get_client", lambda: None)
        monkeypatch.setattr(mode_steps, "recorded", state.recorded)
        monkeypatch.setattr(mode_steps, "advance", state.advance)
        monkeypatch.setattr(mode_steps, "mark_passed", state.mark_passed)
        monkeypatch.setattr(machines, "fleet_at", state.fleet_at)
        monkeypatch.setattr(records_boot, "relabel_page", state.page)

        async def work_refused() -> list[str]:
            return []

        monkeypatch.setattr(org_registry, "work_refused", work_refused)
        return state

    return make


def _page(sent: int, last: list[str] | None, *, held: bool = False) -> records_boot.RelabelPage:
    return records_boot.RelabelPage(read=3, sent=sent, skipped=0, last=last, held=held)


K1 = ["acme", "team", str(UUID(int=1))]
K2 = ["acme", "team", str(UUID(int=2))]


async def test_the_walk_waits_while_a_live_process_publishes_no_record_label(walk: Any) -> None:
    state = walk([_page(1, K1)], fleet=False)
    out = await record_relabel.run_pass()
    assert "waiting" in out and state.reads == [] and state.records == []
    assert record_relabel._passed is False


async def test_a_first_pass_walks_from_the_start_and_marks_the_walk_passed(walk: Any) -> None:
    state = walk([_page(1, K1), _page(2, K2), _page(0, None)])
    out = await record_relabel.run_pass()
    assert state.reads == [START, K1, K2]
    assert state.records == [K1, K2, "passed"]
    assert out == {"heads": 9, "sent": 3, "skipped": 0, "passed": 1}


async def test_a_pass_goes_on_from_the_recorded_cursor(walk: Any) -> None:
    state = walk([_page(0, K2), _page(0, None)])
    state.cursor = K1
    await record_relabel.run_pass()
    assert state.reads == [K1, K2] and state.records == [K2, "passed"]


async def test_a_passed_walk_reads_its_record_once_and_then_nothing(walk: Any) -> None:
    state = walk([])
    state.passed = True
    assert await record_relabel.run_pass() == {}
    assert await record_relabel.run_pass() == {}
    # One record read, no fleet read, no page.
    assert state.calls == ["recorded"] and state.reads == []


async def test_a_pass_starts_no_page_without_room_for_one(
    walk: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = walk([_page(1, K1), _page(0, None)])
    left = iter([120.0, 10.0])
    monkeypatch.setattr(pass_context, "time_left", lambda: next(left))
    out = await record_relabel.run_pass()
    assert state.reads == [START] and state.records == [K1]
    assert "passed" not in out and record_relabel._passed is False


async def test_a_shut_cell_gate_holds_the_walk_at_its_cursor(walk: Any) -> None:
    state = walk([_page(1, K1, held=True), _page(0, None)])
    assert (await record_relabel.run_pass())["held"] == 1
    assert state.records == [K1] and len(state.reads) == 1
    # Held before its first namespace: nothing moves.
    state = walk([_page(0, START, held=True)])
    await record_relabel.run_pass()
    assert state.records == []


async def test_a_page_that_fails_in_a_way_a_retry_may_pass_is_read_once_more(walk: Any) -> None:
    state = walk([ConnectionResetError("reset"), _page(0, None)])
    assert (await record_relabel.run_pass())["passed"] == 1
    assert state.reads == [START, START]
    state = walk([ValueError("a program's own"), _page(0, None)])
    with pytest.raises(ValueError):
        await record_relabel.run_pass()
    assert state.records == []


# ------------------------------------------------------------------ a page of the walk


def _head(rid: int, key: str, **over: Any) -> dict[str, Any]:
    row = {
        "record_id": str(UUID(int=rid)),
        "org": "acme",
        "namespace": "team",
        "schema_name": "vendor",
        "memory_key": key,
        "identity_agent": "agent-1",
        "user_id": "u1",
        "session_id": "-",
        "status": "active",
        "version": 4,
        "created_at": AT,
        "tombstoned_at": None,
    }
    return row | over


class _Stores:
    """The heads `heads_page` answers, each key's heads with their writers' labels, the
    projection's active rows, and the heads sent again."""

    def __init__(self, page: list[dict[str, Any]]) -> None:
        self.page = page
        self.heads: dict[tuple[str, ...], pg_records.Prior] = {}
        self.active: list[dict[str, Any]] = []
        self.sent: list[tuple[str, str, list[str]]] = []
        self.keys: list[Any] = []

    async def heads_page(self, after: Any, limit: int = 0) -> list[dict[str, Any]]:
        return [r for r in self.page if [r["org"], r["namespace"], r["record_id"]] > list(after)]

    async def heads_of_keys(self, org: str, namespace: str, keys: Any) -> Any:
        self.keys.append((org, namespace, list(keys)))
        return {k: p for k, p in self.heads.items() if p.record["org"] == org}

    async def active_of_keys(self, org: str, namespace: str, keys: Any, *, ch: Any) -> Any:
        return [r for r in self.active if r["org"] == org]

    async def republish(self, org: str, namespace: str, heads: Any, closed: Any, due: Any) -> Any:
        assert heads == () and closed == ()
        self.sent.append((org, namespace, [p.record["record_id"] for p in due]))
        return len(due), 0


@pytest.fixture
def stores(monkeypatch: pytest.MonkeyPatch) -> Any:
    def make(page: list[dict[str, Any]]) -> _Stores:
        state = _Stores(page)
        for name in ("heads_page", "heads_of_keys", "active_of_keys", "republish"):
            monkeypatch.setattr(records_copy, name, getattr(state, name))
        return state

    return make


async def test_a_page_sends_again_its_own_heads_the_projection_shows_with_another_label(
    stores: Any,
) -> None:
    """Of a page's heads, the one the projection shows at its version with the defaults
    while its writer's row carries a removal is sent again; one shown with its writer's
    label, or at an older version (a publish still pending), is not, nor is another
    writer's head of a key of the page that the page does not hold."""
    drifted, equal, pending = _head(1, "vendor:a"), _head(2, "vendor:b"), _head(3, "vendor:c")
    other = _head(9, "vendor:a", identity_agent="agent-2")
    state = stores([drifted, equal, pending])
    state.heads = {
        (str(n),): pg_records.Prior(row, [], _LABEL)
        for n, row in enumerate((drifted, equal, pending, other))
    }
    state.active = [drifted, equal | _LABEL, pending | {"version": 3}, other]
    page = await records_boot.relabel_page(START, [], ch=None)
    assert state.sent == [("acme", "team", [drifted["record_id"]])]
    assert state.keys == [
        ("acme", "team", [("vendor", "vendor:a"), ("vendor", "vendor:b"), ("vendor", "vendor:c")])
    ]
    assert page == records_boot.RelabelPage(3, 1, 0, ["acme", "team", pending["record_id"]])
    # The next page finds no head past it: the walk has read every head.
    assert await records_boot.relabel_page(page.last or [], [], ch=None) == (0, 0, 0, None, False)


async def test_a_page_skips_an_org_that_takes_no_work_and_holds_at_a_shut_cell_gate(
    stores: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _head(1, "vendor:a", org="beta")
    second = _head(2, "vendor:a", org="gamma")
    state = stores([first, second])
    state.heads = {("b",): pg_records.Prior(first, [], _LABEL)}
    state.active = [first, second]
    page = await records_boot.relabel_page(START, ["beta", "gamma"], ch=None)
    assert state.sent == [] and (page.skipped, page.held) == (2, False)
    assert page.last == ["gamma", "team", second["record_id"]]
    # A shut gate refuses every org for no state of its own: the page stops before it.
    monkeypatch.setattr(org_registry, "gate_shut", lambda: True)
    monkeypatch.setattr(org_registry, "takes_work", lambda org, refused: org == "beta")
    page = await records_boot.relabel_page(START, [], ch=None)
    assert state.sent == [("beta", "team", [first["record_id"]])]
    assert page.held and page.last == ["beta", "team", first["record_id"]]


# ------------------------------------------------------------------ the statements


async def test_the_heads_page_reads_past_the_cursor_in_the_order_of_the_id_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        sent.append((sql, args))
        return [{"org": "acme", "namespace": "team", "record_id": str(UUID(int=1))}]

    monkeypatch.setattr(pg, "fetch", fetch)
    rows = await records_copy.heads_page(K1, 5)
    ((sql, args),) = sent
    assert "(org, namespace, record_id) > ($1, $2, $3::uuid)" in sql
    assert "ORDER BY org, namespace, record_id LIMIT $4" in sql
    assert args == (*K1, 5) and rows[0]["record_id"] == str(UUID(int=1))


async def test_the_walks_record_is_read_moved_and_passed_through_the_step_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: list[tuple[str, tuple[Any, ...]]] = []
    row: dict[str, Any] | None = None

    async def fetchrow(sql: str, *args: Any) -> Any:
        assert sql == mode_steps._READ
        return row

    async def execute(sql: str, *args: Any) -> str:
        sent.append((sql, args))
        return "OK"

    monkeypatch.setattr(pg, "fetchrow", fetchrow)
    monkeypatch.setattr(pg, "execute", execute)
    assert await mode_steps.recorded("walk") == (None, False)
    row = {"cursor": K1, "passed_at": None}
    assert await mode_steps.recorded("walk") == (K1, False)
    row = {"cursor": None, "passed_at": AT}
    assert await mode_steps.recorded("walk") == (None, True)
    await mode_steps.advance("walk", K1)
    await mode_steps.mark_passed("walk")
    assert sent == [(mode_steps._ADVANCE, ("walk", K1)), (mode_steps._PASS, ("walk",))]
