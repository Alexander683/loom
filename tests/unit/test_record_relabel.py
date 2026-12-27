"""The one-time relabel of the record heads under the Postgres authority
(server/memory/workers/record_relabel.py, `records_boot.relabel_page`): the walk waits
until every live process publishes record labels and no `record.publish` job enqueued
before then is open, walks the heads page by page from the cursor its record holds, keeps
the orgs whose heads it skipped and walks each alone once it takes work, drops one that is
deleting, deleted or holds no head, marks the record passed when no org is left, and then
reads nothing; a page sends again only the heads of its own that the projection shows at
their version with other label columns than their writer's row, skips an org that takes
no work, and holds at its cursor while the cell gate is shut. A ClickHouse restore to a
point before the walk passed deletes its record. The statements run against both stores
in tests/integration/test_records_writers_pg.py."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import pytest

from server.auth import machines
from server.core import jobs, mode_steps, org_registry, pg
from server.memory.app import records_boot
from server.memory.store import pg_records, records_copy
from server.memory.workers import record_relabel
from server.settings import settings
from server.workers import pass_context

AT = datetime(2026, 3, 1, 12, 0, 0)
SINCE = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
START = list(records_copy.HEADS_START)
_LABEL = {
    "input_namespaces": [],
    "label_set_id": 0,
    "reach_removed": ["hr#3:default_label"],
    "derived_from_run": "",
}


def _cursor(
    after: list[str] | None, skipped: tuple[str, ...] = (), org: str | None = None
) -> dict[str, Any]:
    """A recorded cursor past the wait on the jobs that predate the labels."""
    return {"since": None, "after": after, "skipped": list(skipped), "org": org}


class _Walk:
    """The walk's record, the fleet's answer, the open jobs, the orgs' states and the pages
    `relabel_page` answers in turn, with what the worker read and wrote."""

    def __init__(self, pages: list[Any], *, fleet: bool = True) -> None:
        self.cursor: Any = _cursor(START)
        self.passed_at: datetime | None = None
        self.fleet = fleet
        self.pages = pages
        self.open_jobs = False
        self.working: set[str] = set()  # the orgs a round may take: those that take work
        self.retired: set[str] = set()
        self.headless: set[str] = set()
        self.reads: list[tuple[list[str], str | None]] = []
        self.records: list[Any] = []
        self.calls: list[str] = []

    async def recorded(self, step: str) -> tuple[Any, datetime | None]:
        assert step == records_boot.RELABEL_STEP
        self.calls.append("recorded")
        return self.cursor, self.passed_at

    async def advance(self, step: str, cursor: Any) -> None:
        self.records.append(cursor)
        self.cursor = cursor

    async def mark_passed(self, step: str) -> None:
        self.records.append("passed")
        self.cursor, self.passed_at = None, SINCE

    async def fleet_at(self, ch: Any, migration: int) -> bool:
        assert migration == records_boot.RECORD_LABELS_MIGRATION
        self.calls.append("fleet")
        return self.fleet

    async def open_before(self, kind: str, at: datetime) -> bool:
        assert (kind, at) == (pg_records.KIND, SINCE)
        return self.open_jobs

    async def clock(self) -> datetime:
        return SINCE

    async def retired_of(self, orgs: Any) -> set[str]:
        return self.retired & set(orgs)

    async def orgs_with_heads(self, orgs: Any) -> set[str]:
        return set(orgs) - self.headless

    def takes_work(self, org: str, refused: Any) -> bool:
        return org in self.working

    async def page(self, after: list[str], refused: Any, *, ch: Any, only: Any) -> Any:
        self.reads.append((list(after), only))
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
        monkeypatch.setattr(jobs, "open_before", state.open_before)
        monkeypatch.setattr(records_copy, "clock", state.clock)
        monkeypatch.setattr(records_copy, "orgs_with_heads", state.orgs_with_heads)
        monkeypatch.setattr(org_registry, "retired_of", state.retired_of)
        monkeypatch.setattr(org_registry, "takes_work", state.takes_work)
        monkeypatch.setattr(records_boot, "relabel_page", state.page)

        async def work_refused() -> list[str]:
            return []

        monkeypatch.setattr(org_registry, "work_refused", work_refused)
        return state

    return make


def _page(
    sent: int, last: list[str] | None, *, held: bool = False, left_out: tuple[str, ...] = ()
) -> records_boot.RelabelPage:
    return records_boot.RelabelPage(3, sent, 3 * len(left_out), last, held, left_out)


K1 = ["acme", "team", str(UUID(int=1))]
K2 = ["acme", "team", str(UUID(int=2))]
B1 = ["beta", "team", str(UUID(int=5))]
BETA = ["beta", *START[1:]]
GAMMA = ["gamma", *START[1:]]


async def test_the_walk_waits_while_a_live_process_publishes_no_record_label(walk: Any) -> None:
    state = walk([_page(1, K1)], fleet=False)
    state.cursor = None
    out = await record_relabel.run_pass()
    assert "waiting" in out and state.reads == [] and state.records == []
    assert record_relabel._passed is False


async def test_the_walk_waits_while_a_job_enqueued_before_the_labels_is_open(walk: Any) -> None:
    """The first pass that finds the fleet publishing labels records when, on Postgres's
    clock; the walk reads no head while a `record.publish` job enqueued before then is
    open, and starts once none is."""
    state = walk([_page(0, None)])
    state.cursor, state.open_jobs = None, True
    out = await record_relabel.run_pass()
    first = {"since": SINCE.isoformat(), "after": START, "skipped": [], "org": None}
    assert "waiting" in out and state.records == [first] and state.reads == []
    state.open_jobs = False
    assert (await record_relabel.run_pass())["passed"] == 1
    assert state.records == [first, _cursor(START), _cursor(None), "passed"]
    assert state.reads == [(START, None)]


async def test_a_first_pass_walks_from_the_start_and_marks_the_walk_passed(walk: Any) -> None:
    state = walk([_page(1, K1), _page(2, K2), _page(0, None)])
    out = await record_relabel.run_pass()
    assert state.reads == [(START, None), (K1, None), (K2, None)]
    assert state.records == [_cursor(K1), _cursor(K2), _cursor(None), "passed"]
    assert out == {"heads": 9, "sent": 3, "skipped": 0, "passed": 1}


async def test_a_pass_goes_on_from_the_recorded_cursor(walk: Any) -> None:
    state = walk([_page(0, K2), _page(0, None)])
    state.cursor = _cursor(K1)
    await record_relabel.run_pass()
    assert state.reads == [(K1, None), (K2, None)]
    assert state.records == [_cursor(K2), _cursor(None), "passed"]


async def test_a_passed_walk_reads_its_record_once_and_then_nothing(walk: Any) -> None:
    state = walk([])
    state.passed_at = SINCE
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
    assert state.reads == [(START, None)] and state.records == [_cursor(K1)]
    assert "passed" not in out and record_relabel._passed is False


async def test_a_shut_cell_gate_holds_the_walk_at_its_cursor(walk: Any) -> None:
    state = walk([_page(1, K1, held=True), _page(0, None)])
    assert (await record_relabel.run_pass())["held"] == 1
    assert state.records == [_cursor(K1)] and len(state.reads) == 1
    # Held before its first namespace: nothing moves.
    state = walk([_page(0, START, held=True)])
    await record_relabel.run_pass()
    assert state.records == []


async def test_a_page_that_fails_in_a_way_a_retry_may_pass_is_read_once_more(walk: Any) -> None:
    state = walk([ConnectionResetError("reset"), _page(0, None)])
    assert (await record_relabel.run_pass())["passed"] == 1
    assert state.reads == [(START, None), (START, None)]
    state = walk([ValueError("a program's own"), _page(0, None)])
    with pytest.raises(ValueError):
        await record_relabel.run_pass()
    assert state.records == []


async def test_a_skipped_org_is_walked_alone_once_it_takes_work(walk: Any) -> None:
    """The heads of an org that takes no work are skipped and the org kept in the cursor;
    the record is not marked passed while it takes no work, and once it does its heads
    are walked alone from its first, after which the walk passes."""
    state = walk([_page(0, K1, left_out=("beta",)), _page(0, None)])
    out = await record_relabel.run_pass()
    assert out == {"heads": 6, "sent": 0, "skipped": 3, "pending_orgs": 1}
    assert state.records == [_cursor(K1, ("beta",)), _cursor(None, ("beta",))]
    assert record_relabel._passed is False and state.passed_at is None
    # A later pass, the org still suspended: nothing is read, nothing moves.
    assert await record_relabel.run_pass() == {"pending_orgs": 1}
    assert len(state.records) == 2 and len(state.reads) == 2
    # Once it takes work, its heads are walked alone, and then the walk passes.
    state.working = {"beta"}
    state.pages = [_page(1, B1), _page(0, None)]
    assert (await record_relabel.run_pass())["passed"] == 1
    assert state.reads[2:] == [(BETA, "beta"), (B1, "beta")]
    assert state.records[2:] == [
        _cursor(BETA, org="beta"),
        _cursor(B1, org="beta"),
        _cursor(None, org="beta"),
        "passed",
    ]


async def test_an_org_suspended_again_in_its_own_round_stays_left_to_walk(walk: Any) -> None:
    b2 = ["beta", "team", str(UUID(int=6))]
    state = walk([_page(0, b2, left_out=("beta",)), _page(0, None)])
    state.cursor = _cursor(B1, org="beta")
    out = await record_relabel.run_pass()
    assert out["pending_orgs"] == 1 and state.passed_at is None
    assert state.records == [
        _cursor(b2, ("beta",), "beta"),
        _cursor(None, ("beta",), "beta"),
        _cursor(None, ("beta",)),
    ]


async def test_a_deleted_or_headless_skipped_org_is_dropped(walk: Any) -> None:
    """At the end of a round, a skipped org that is deleting or deleted, or that holds no
    head any longer, is dropped; another that takes work is walked, and the walk passes
    with none left."""
    state = walk([_page(0, K1, left_out=("beta", "delta", "gamma")), _page(0, None)])
    state.retired, state.headless, state.working = {"beta"}, {"delta"}, {"gamma"}
    state.pages.append(_page(0, None))
    assert (await record_relabel.run_pass())["passed"] == 1
    assert state.reads == [(START, None), (K1, None), (GAMMA, "gamma")]
    assert state.records[-3:] == [
        _cursor(GAMMA, org="gamma"),
        _cursor(None, org="gamma"),
        "passed",
    ]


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

    async def heads_page(self, after: Any, limit: int = 0, *, org: Any) -> list[dict[str, Any]]:
        return [
            r
            for r in self.page
            if [r["org"], r["namespace"], r["record_id"]] > list(after) and org in (None, r["org"])
        ]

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
    label, or at an older version (a publish still pending, whose job carries its label
    since the walk starts only once no job enqueued without one is open), is not, nor is
    another writer's head of a key of the page that the page does not hold."""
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
    assert await records_boot.relabel_page(page.last or [], [], ch=None) == (
        0,
        0,
        0,
        None,
        False,
        (),
    )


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
    assert page.left_out == ("beta", "gamma")
    # A round of one org reads that org's heads alone.
    page = await records_boot.relabel_page(START, [], ch=None, only="beta")
    assert (page.read, page.sent, page.left_out) == (1, 1, ())
    assert page.last == ["beta", "team", first["record_id"]]
    state.sent.clear()
    # A shut gate refuses every org for no state of its own: the page stops before it.
    monkeypatch.setattr(org_registry, "gate_shut", lambda: True)
    monkeypatch.setattr(org_registry, "takes_work", lambda org, refused: org == "beta")
    page = await records_boot.relabel_page(START, [], ch=None)
    assert state.sent == [("beta", "team", [first["record_id"]])]
    assert page.held and page.last == ["beta", "team", first["record_id"]]
    assert page.left_out == ()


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
    assert "$5" not in sql
    assert args == (*K1, 5) and rows[0]["record_id"] == str(UUID(int=1))
    # One org's round: a range of the key that ends at its last head.
    await records_copy.heads_page(BETA, 5, org="beta")
    sql, args = sent[1]
    assert "> ($1, $2, $3::uuid) AND org = $5 ORDER BY" in sql and args == (*BETA, 5, "beta")


async def test_the_orgs_left_to_walk_are_read_by_their_heads_jobs_and_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which skipped orgs hold a head, whether a `record.publish` job enqueued before a
    time is open, and which orgs are deleting or deleted: on a cell by their rows in
    `loom.orgs`, where a deleted org keeps one and an org with no row is neither; else as
    the deployment's own directory says."""
    sent: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        sent.append((sql, args))
        return [{"org": "beta"}]

    async def fetchval(sql: str, *args: Any) -> Any:
        sent.append((sql, args))
        return True

    monkeypatch.setattr(pg, "fetch", fetch)
    monkeypatch.setattr(pg, "fetchval", fetchval)
    assert await records_copy.orgs_with_heads(["beta", "gamma"]) == {"beta"}
    assert "EXISTS (SELECT 1 FROM loom.records r WHERE r.org = o)" in sent[-1][0]
    assert sent[-1][1] == (["beta", "gamma"],)
    assert await jobs.open_before(pg_records.KIND, SINCE) is True
    assert "j.state IN ('ready', 'running') AND j.created_at < $2" in sent[-1][0]
    assert sent[-1][1] == (pg_records.KIND, SINCE)
    monkeypatch.setattr(settings, "cell", "eu-1")
    assert await org_registry.retired_of(["gamma", "beta"]) == {"beta"}
    assert sent[-1] == (org_registry._RETIRED_OF, (["beta", "gamma"], ["deleting", "deleted"]))
    monkeypatch.setattr(settings, "cell", "")
    monkeypatch.setattr(org_registry, "retired", lambda org: org == "gamma")
    assert await org_registry.retired_of(["gamma", "beta"]) == {"gamma"}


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

    async def execute_in_transaction(sql: str, *args: Any) -> str:
        sent.append((sql, args))
        return "DELETE 1"

    monkeypatch.setattr(pg, "fetchrow", fetchrow)
    monkeypatch.setattr(pg, "execute", execute)
    monkeypatch.setattr(pg, "execute_in_transaction", execute_in_transaction)
    assert await mode_steps.recorded("walk") == (None, None)
    row = {"cursor": K1, "passed_at": None}
    assert await mode_steps.recorded("walk") == (K1, None)
    row = {"cursor": None, "passed_at": AT}
    assert await mode_steps.recorded("walk") == (None, AT)
    await mode_steps.advance("walk", K1)
    await mode_steps.mark_passed("walk")
    await mode_steps.forget("walk")
    assert sent == [
        (mode_steps._ADVANCE, ("walk", K1)),
        (mode_steps._PASS, ("walk",)),
        ("DELETE FROM loom.mode_step_passes WHERE step = $1", ("walk",)),
    ]


# ------------------------------------------------------------------ after a restore


class _Record:
    """The walk's record as `mode_steps.recorded` reads it, and whether it was deleted."""

    def __init__(self, cursor: Any, passed_at: datetime | None) -> None:
        self.cursor, self.passed_at, self.forgotten = cursor, passed_at, False

    async def recorded(self, step: str) -> tuple[Any, datetime | None]:
        assert step == records_boot.RELABEL_STEP
        return self.cursor, self.passed_at

    async def forget(self, step: str) -> None:
        assert step == records_boot.RELABEL_STEP
        self.forgotten = True


@pytest.mark.parametrize(
    ("cursor", "passed_at", "again"),
    [
        # Passed after the point (less the write margin): the restore took its sends back.
        (None, SINCE + timedelta(minutes=1), True),
        (None, SINCE, True),
        # Still walking: the heads behind its cursor may have lost their sends.
        (_cursor(K1), None, True),
        # Passed before the point: ClickHouse holds every version it sent.
        (None, SINCE - timedelta(minutes=1), False),
        # Never started: the worker walks every head anyway.
        (None, None, False),
    ],
)
async def test_a_clickhouse_restore_before_the_walk_passed_deletes_its_record(
    monkeypatch: pytest.MonkeyPatch, cursor: Any, passed_at: datetime | None, again: bool
) -> None:
    record = _Record(cursor, passed_at)
    monkeypatch.setattr(mode_steps, "recorded", record.recorded)
    monkeypatch.setattr(mode_steps, "forget", record.forget)
    # A naive point is UTC, as `passed_at` is.
    after = SINCE.replace(tzinfo=None)
    assert await records_boot.relabel_after_restore(after, apply=False) is again
    assert record.forgotten is False
    assert await records_boot.relabel_after_restore(after, apply=True) is again
    assert record.forgotten is again


@pytest.mark.parametrize(("store", "asked"), [("clickhouse", True), ("postgres", False)])
async def test_the_reconcile_deletes_the_walks_record_after_a_clickhouse_restore_alone(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    store: Any,
    asked: bool,
) -> None:
    from server.cli import restore as cli_restore

    calls: list[tuple[datetime, bool]] = []

    async def reconcile_after_restore(after: datetime, *, apply: bool, ch: Any) -> Any:
        return 0, 0

    async def relabel_after_restore(after: datetime, *, apply: bool) -> bool:
        calls.append((after, apply))
        return True

    monkeypatch.setattr(records_boot, "reconcile_after_restore", reconcile_after_restore)
    monkeypatch.setattr(records_boot, "relabel_after_restore", relabel_after_restore)
    await cli_restore._records(AT, store, apply=True, ch=None, steps=[])
    assert calls == ([(AT, True)] if asked else [])
    assert ("record relabel: its record deleted" in capsys.readouterr().out) is asked
