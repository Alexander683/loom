"""The `copy/documents` row of each document namespace: the index worker's pass counts
every namespace's copy rows once a day, and an embedding rebuild's publication at once.

A defect these fail on: a count written for a derived shadow, whose rows are its
target's, or for an org that takes no work; a counted shadow left unfilled, a fill that
runs into the upkeep's end of the pass's budget or gets no time once the builds used it
up, or one that waits, leaves a shadow or fails without the fill coming back sooner, or
that counts every namespace again to come back; a row written again when it already
says the count; a key
of the row lost to the count other than a walk's; the ready time stamped again on a
row that was already ready; one namespace's failed write costing the others theirs; rows
written one after another, or all at once; a count read every pass, or a failed read
retried every pass or failing the worker's pass; a shadow counted by the census, which
never finds it ready.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

import pytest

from server.core import org_registry
from server.core.naming import shadow_of
from server.core.vectors.index import build
from server.core.vectors.index import domain as vi
from server.knowledge.app import shadow_copy, vector_ivf_maintenance
from server.knowledge.app import vector_copy_state as copy_state
from server.workers import pass_context

MODEL = "fake-ngram-4"


class _World:
    """The counts `copy_repo.copy_namespaces` reads, the copy rows `read_slots` reads,
    and the `ready` rows the pass writes."""

    def __init__(self) -> None:
        self.counts: dict[tuple[str, str], int] = {("o", "docs"): 7, ("o", "notes"): 2}
        self.rows: list[dict[str, Any]] = []
        self.written: list[tuple[str, str, dict[str, Any], tuple[str, ...]]] = []
        self.reads = 0
        self.fail_read: Exception | None = None
        self.fail_write: set[str] = set()
        # The counted keys and the deadline each shadow pass took, and what it answers or
        # raises.
        self.filled: list[list[tuple[str, str]]] = []
        self.deadlines: list[float] = []
        self.fill: shadow_copy.Filled | BaseException = shadow_copy.Filled()
        self.model = MODEL


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    async def copy_namespaces(*, model: str, ch: Any = None) -> dict[tuple[str, str], int]:
        assert model == w.model
        w.reads += 1
        if w.fail_read:
            raise w.fail_read
        return dict(w.counts)

    async def read_slots(spec: Any, slots: list[str], **kw: Any) -> list[dict[str, Any]]:
        assert slots == [copy_state.COPY_SLOT]
        return w.rows

    async def write_ready(
        org: str, ns: str, detail: dict[str, Any], *, actor: str, stamp: tuple[str, ...] = ()
    ) -> None:
        if ns in w.fail_write:
            raise RuntimeError("refused")
        w.written.append((org, ns, dict(detail), stamp))

    class _Embedder:
        @property
        def model_name(self) -> str:
            return w.model

    async def nothing_refused() -> list[str]:
        return []

    async def fill(
        model: str, counted: Any, refused: Any, *, deadline: float
    ) -> shadow_copy.Filled:
        assert model == w.model
        w.filled.append(sorted(counted))
        w.deadlines.append(deadline)
        if isinstance(w.fill, BaseException):
            raise w.fill
        return w.fill

    monkeypatch.setattr(copy_state.copy_repo, "copy_namespaces", copy_namespaces)
    monkeypatch.setattr(copy_state.index_state, "read_slots", read_slots)
    monkeypatch.setattr(copy_state, "write_ready", write_ready)
    monkeypatch.setattr(copy_state, "get_embedder", lambda: _Embedder())
    monkeypatch.setattr(copy_state.shadow_copy, "fill", fill)
    monkeypatch.setattr(org_registry, "work_refused", nothing_refused)
    monkeypatch.setattr(org_registry, "takes_work", lambda org, refused: org not in refused)
    copy_state.reset()
    return w


PASS_STARTED = 12.5


def _after(refused: list[str] | None = None) -> build.AfterPass:
    return build.AfterPass(states=[], started=PASS_STARTED, refused=refused, flights=None)  # type: ignore[arg-type]


def test_a_count_keeps_every_key_but_a_walks_and_is_none_when_the_row_says_it() -> None:
    detail = {"model": MODEL, "copied": 7, "total": 7, "generation": 3, "phase": "walk"}
    assert copy_state.counted(vi.READY, detail, model=MODEL, rows=7) == {}
    assert copy_state.counted(vi.READY, detail, model=MODEL, rows=8) == {
        "model": MODEL,
        "copied": 8,
        "total": 8,
        "generation": 3,
    }
    assert copy_state.counted(vi.READY, detail, model="other", rows=7)["model"] == "other"
    assert copy_state.counted(vi.BACKFILLING, detail, model=MODEL, rows=7)["total"] == 7


async def test_the_pass_writes_each_namespace_its_count_once_a_day(world: _World) -> None:
    assert await copy_state.run_once(_after([])) == {"copy.counted": 2}
    assert world.written == [
        ("o", "docs", {"model": MODEL, "copied": 7, "total": 7}, (vi.READY_AT,)),
        ("o", "notes", {"model": MODEL, "copied": 2, "total": 2}, (vi.READY_AT,)),
    ]
    assert await copy_state.run_once(_after([])) == {} and world.reads == 1


async def test_a_pass_whose_orgs_are_unread_counts_nothing(world: _World) -> None:
    assert await copy_state.run_once(_after(None)) == {}
    assert world.reads == 0


async def test_a_shadow_and_an_org_that_takes_no_work_get_no_row(world: _World) -> None:
    world.counts[("o", shadow_of("docs"))] = 4
    world.counts[("held", "docs")] = 5
    assert await copy_state.run_once(_after(["held"])) == {"copy.counted": 2}
    assert [(org, ns) for org, ns, _, _ in world.written] == [("o", "docs"), ("o", "notes")]


async def test_the_counted_shadows_are_filled_after_the_count(world: _World) -> None:
    """The shadow pass takes the shadows of the count's read, and its outcomes join the
    count's; a count with no shadow fills nothing."""
    world.counts[("o", shadow_of("docs"))] = 4
    world.fill = shadow_copy.Filled(Counter({shadow_copy.FILLED: 1}))
    assert await copy_state.run_once(_after([])) == {"copy.counted": 2, shadow_copy.FILLED: 1}
    assert world.filled == [[("o", shadow_of("docs"))]]

    copy_state.reset()
    del world.counts[("o", shadow_of("docs"))]
    await copy_state.run_once(_after([]))
    assert len(world.filled) == 1


async def test_the_fill_leaves_the_upkeep_its_end_and_runs_at_least_its_least(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fill begins no statement where the `ivf` builds stop, short of the pass's budget
    by the upkeep's end, but where the builds and the count used that up, it still runs
    `FILL_LEAST_SECONDS` from its own start."""
    now = [PASS_STARTED + 30]
    monkeypatch.setattr(copy_state.time, "monotonic", lambda: now[0])
    world.counts[("o", shadow_of("docs"))] = 4
    await copy_state.run_once(_after([]))
    end = PASS_STARTED + build.PASS_BUDGET_SECONDS - vector_ivf_maintenance.UPKEEP_SECONDS
    assert world.deadlines == [end]

    copy_state.reset()
    now[0] = PASS_STARTED + build.PASS_BUDGET_SECONDS
    await copy_state.run_once(_after([]))
    assert world.deadlines[1] == now[0] + copy_state.FILL_LEAST_SECONDS


@pytest.mark.parametrize(
    "fill",
    [
        shadow_copy.Filled(Counter({shadow_copy.WAITING: 1}), waiting=True),
        shadow_copy.Filled(Counter({shadow_copy.PENDING: 1}), pending=True),
        RuntimeError("down"),
    ],
)
async def test_a_shadow_pass_that_waits_leaves_or_fails_brings_the_fill_back_sooner(
    world: _World, monkeypatch: pytest.MonkeyPatch, fill: shadow_copy.Filled | Exception
) -> None:
    """A process below the shadow copy's migration writes a shadow's chunks with no copy
    row, a pass that left a shadow unfilled, its deadline's or a failed fill's, goes on
    from its place, and a failed pass filled nothing: the same shadows are filled again
    after the retry wait, with no count of the deployment, until a fill ends with none
    left."""
    now = [100.0]
    monkeypatch.setattr(copy_state.time, "monotonic", lambda: now[0])
    world.counts[("o", shadow_of("docs"))] = 4
    world.fill = fill
    counted = {"copy.counted": 2}
    assert await copy_state.run_once(_after([])) == counted | dict(getattr(fill, "outcome", {}))
    now[0] += copy_state.COUNT_RETRY_SECONDS - 1
    assert await copy_state.run_once(_after([])) == {} and len(world.filled) == 1
    now[0] += 1
    world.fill = shadow_copy.Filled(Counter({shadow_copy.FILLED: 1}))
    assert await copy_state.run_once(_after([])) == {shadow_copy.FILLED: 1}
    assert world.reads == 1 and world.filled[1] == [("o", shadow_of("docs"))]
    now[0] += copy_state.COUNT_RETRY_SECONDS
    assert await copy_state.run_once(_after([])) == {} and len(world.filled) == 2


async def test_a_pass_stopped_inside_the_fill_brings_the_fill_back_sooner(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop raises through the pass, and the shadows it left are filled after the retry
    wait, not a day later."""
    now = [100.0]
    monkeypatch.setattr(copy_state.time, "monotonic", lambda: now[0])
    world.counts[("o", shadow_of("docs"))] = 4
    world.fill = pass_context.PassStopped()
    with pytest.raises(pass_context.PassStopped):
        await copy_state.run_once(_after([]))
    now[0] += copy_state.COUNT_RETRY_SECONDS
    world.fill = shadow_copy.Filled()
    await copy_state.run_once(_after([]))
    assert world.reads == 1 and len(world.filled) == 2


async def test_a_left_fill_of_another_model_waits_for_the_count(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shadows a count of a model an embedding rebuild replaced left are not filled
    for the new model before its own count lists them."""
    now = [100.0]
    monkeypatch.setattr(copy_state.time, "monotonic", lambda: now[0])
    world.counts[("o", shadow_of("docs"))] = 4
    world.fill = shadow_copy.Filled(pending=True)
    await copy_state.run_once(_after([]))
    world.model = "next-model"
    now[0] += copy_state.COUNT_RETRY_SECONDS
    assert await copy_state.run_once(_after([])) == {} and len(world.filled) == 1


async def test_a_row_of_the_count_is_left_and_a_ready_one_keeps_its_time(world: _World) -> None:
    world.rows = [
        {
            "org": "o",
            "namespace": "docs",
            "value": vi.READY,
            "detail": {"model": MODEL, "copied": 7, "total": 7},
        },
        {
            "org": "o",
            "namespace": "notes",
            "value": vi.READY,
            "detail": {"model": MODEL, "copied": 1, "total": 1, "generation": 2},
        },
    ]
    assert await copy_state.run_once(_after([])) == {"copy.counted": 1}
    assert world.written == [
        ("o", "notes", {"model": MODEL, "copied": 2, "total": 2, "generation": 2}, ()),
    ]


async def test_one_failed_write_costs_no_other_namespace_its_row(world: _World) -> None:
    world.fail_write = {"docs"}
    assert await copy_state.run_once(_after([])) == {"copy.failed": 1, "copy.counted": 1}
    assert [ns for _, ns, _, _ in world.written] == ["notes"]


async def test_an_unread_count_is_tried_again_after_its_retry_wait(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [100.0]
    monkeypatch.setattr(copy_state.time, "monotonic", lambda: now[0])
    world.fail_read = RuntimeError("timeout")
    assert await copy_state.run_once(_after([])) == {}
    now[0] += copy_state.COUNT_RETRY_SECONDS - 1
    assert await copy_state.run_once(_after([])) == {} and world.reads == 1
    world.fail_read = None
    now[0] += 1
    assert await copy_state.run_once(_after([])) == {"copy.counted": 2}
    now[0] += copy_state.COUNT_SECONDS - 1
    assert await copy_state.run_once(_after([])) == {} and world.reads == 2


async def test_a_publication_counts_its_model_at_once(world: _World) -> None:
    assert await copy_state.run_once(_after([])) == {"copy.counted": 2}
    world.rows = []
    world.counts[("o", "docs")] = 9
    assert await copy_state.recount(MODEL) == {"copy.counted": 2}
    assert world.reads == 2 and world.written[-2][2]["total"] == 9


async def test_a_count_writes_a_bounded_number_of_rows_at_once(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.counts = {("o", f"ns{i:02d}"): 1 for i in range(3 * copy_state.WRITES_AT_ONCE)}
    open_now, most = [0], [0]

    async def write_ready(
        org: str, ns: str, detail: dict[str, Any], *, actor: str, stamp: tuple[str, ...] = ()
    ) -> None:
        open_now[0] += 1
        most[0] = max(most[0], open_now[0])
        await asyncio.sleep(0)
        open_now[0] -= 1
        world.written.append((org, ns, dict(detail), stamp))

    monkeypatch.setattr(copy_state, "write_ready", write_ready)
    assert await copy_state.recount(MODEL) == {"copy.counted": len(world.counts)}
    assert most[0] == copy_state.WRITES_AT_ONCE
    assert sorted(ns for _, ns, _, _ in world.written) == sorted(n for _, n in world.counts)


async def test_the_census_counts_the_ready_copies_of_every_namespace_but_a_shadow(
    world: _World,
) -> None:
    """A shadow keeps its chunks' vectors through the migration the census comes before,
    and its fill's row is its target's, so the census counts no shadow."""
    world.counts[("o", shadow_of("docs"))] = 4
    world.rows = [{"org": "o", "namespace": "docs", "value": vi.READY, "detail": {"model": MODEL}}]
    assert await copy_state.census(MODEL, ch=object()) == (1, 2)
    world.rows.append(
        {"org": "o", "namespace": "notes", "value": vi.READY, "detail": {"model": MODEL}}
    )
    assert await copy_state.census(MODEL, ch=object()) == (2, 2)


class _Ledger:
    def __init__(self, n: int) -> None:
        self.n = n

    async def query_one(self, sql: str, params: Any = None) -> dict[str, Any]:
        assert "_chunk_vectors_in_copy.sql" in sql and "FROM loom._migrations FINAL" in sql
        return {"n": self.n}


@pytest.mark.parametrize(("n", "whole"), [(0, False), (1, True)])
async def test_the_copies_are_whole_once_the_ledger_records_the_migration(
    n: int, whole: bool
) -> None:
    assert await copy_state.copies_whole(ch=_Ledger(n)) is whole
