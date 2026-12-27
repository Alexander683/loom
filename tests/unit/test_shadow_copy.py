"""The fill of a derived shadow's copy and whether a search reads it
(`server/knowledge/app/shadow_copy.py`), CH-free.

A defect these fail on: a search through the copy of a shadow whose target's row does not
say `ready` for the search's model, or while a process below the migration is live; a
fill while such a process is live, or before a writer's fleet read kept from then has
lapsed; a filled shadow filled again with no such process since the pass before, or not
filled again after one; a refill that reads as filled while it runs, or that is not
tried again once it failed; a statement sent before its start and the walk's place are
recorded on the target's row; a pass that runs past the worker's budget, or that starts a
shadow's walk over instead of going on from its place; a row marked `ready` before the
re-stamp; one shadow's failed fill costing the others theirs; a pass outside its query
tag; a publication that leaves a shadow marked.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from server.core import instances, org_registry
from server.core.ch import current_query_tag
from server.core.naming import shadow_of
from server.core.vectors.index import build, copy_fill, methods
from server.core.vectors.index import domain as vi
from server.core.vectors.index import state as index_state
from server.knowledge.app import shadow_copy
from server.knowledge.domain import vector_copy
from server.workers import pass_context

MODEL = "fake-ngram-4"
DOCS, NOTES = shadow_of("docs"), shadow_of("notes")
_MS = 1000
# The walk of every shadow: two statements, the first a full one.
_UPTO = (("doc://a", 3), ("doc://b", 1))


class _World:
    """The fleet, the beats of the processes below the migration, the target rows, the
    pass's clock, and what the walk, the fill, the re-stamp and the row writes did, in
    order."""

    def __init__(self) -> None:
        self.at_migration = True
        self.below_live = False
        self.below_age_ms = 10**12  # no process below the migration has ever beaten
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.events: list[tuple[Any, ...]] = []
        self.failing: set[str] = set()
        self.tags: list[str] = []
        self.now = 1000.0
        # The fill statements sent, and the one after which the pass's budget is spent.
        self.statements = 0
        self.spend_at: int | None = None

    def ready(self, org: str, target: str, model: str = MODEL) -> None:
        self.rows[(org, target)] = {"value": vi.READY, "detail": {"model": model}}


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    w = _World()

    async def fleet_at_cached(migration: int) -> bool:
        assert migration == vector_copy.SHADOW_COPY_MIGRATION
        return w.at_migration

    async def read_below(ch: Any, migration: int) -> tuple[int, bool]:
        assert migration == vector_copy.SHADOW_COPY_MIGRATION
        return w.below_age_ms, w.below_live

    async def read_slots(spec: Any, slots: list[str], **_: Any) -> list[dict[str, Any]]:
        assert slots == [methods.SHADOW_COPY_SLOT]
        return [
            {"org": org, "namespace": ns, "slot": slots[0], **row}
            for (org, ns), row in w.rows.items()
        ]

    async def write_slot(spec: Any, org: str, ns: str, slot: str, value: str, **kw: Any) -> None:
        assert slot == methods.SHADOW_COPY_SLOT
        assert kw["keep"] == (vi.FILL_STARTED_AT, vi.READY_AT)
        detail = json.loads(kw["detail"])
        w.rows[(org, ns)] = {"value": value, "detail": detail}
        w.events.append(("row", ns, value, detail.get(shadow_copy.CURSOR), kw.get("stamp", ())))

    async def fill_upto(
        org: str, shadow: str, *, model: str, width: int, after: tuple[str, int]
    ) -> tuple[int, tuple[str, int]] | None:
        assert (model, width) == (MODEL, 8)
        w.tags.append(current_query_tag())
        if shadow in w.failing:
            raise RuntimeError("timeout")
        if after == shadow_copy.START:
            return copy_fill.FILL_ROWS, _UPTO[0]
        return (1, _UPTO[1]) if after == _UPTO[0] else None

    async def fill_shadow(org: str, shadow: str, *, after: Any, upto: Any, **kw: Any) -> int:
        await kw["started"]()
        w.events.append(("fill", shadow, after))
        w.statements += 1
        if w.statements == w.spend_at:
            w.now += build.PASS_BUDGET_SECONDS + 1
        return 2

    async def restamp_shadow(org: str, shadow: str, *, model: str, started: Any) -> int:
        await started()
        w.events.append(("restamp", shadow))
        return 1  # under a batch: none left

    async def copy_width() -> int:
        return 8

    monkeypatch.setattr(instances, "fleet_at_cached", fleet_at_cached)
    monkeypatch.setattr(instances, "read_below", read_below)
    monkeypatch.setattr(instances, "live_window_s", lambda: 30.0)
    monkeypatch.setattr(instances, "FLEET_CACHE_S", 30.0)
    monkeypatch.setattr(index_state, "read_slots", read_slots)
    monkeypatch.setattr(index_state, "write_slot", write_slot)
    monkeypatch.setattr(shadow_copy.copy_repo, "shadow_fill_upto", fill_upto)
    monkeypatch.setattr(shadow_copy.copy_repo, "fill_shadow", fill_shadow)
    monkeypatch.setattr(shadow_copy.copy_repo, "restamp_shadow", restamp_shadow)
    monkeypatch.setattr(shadow_copy.copy_repo, "copy_width", copy_width)
    monkeypatch.setattr(shadow_copy, "get_client", lambda: object())
    monkeypatch.setattr(shadow_copy, "time", SimpleNamespace(monotonic=lambda: w.now))
    monkeypatch.setattr(org_registry, "takes_work", lambda org, refused: org not in refused)
    shadow_copy.reset()
    return w


async def _fill(w: _World, counted: dict[tuple[str, str], int], refused: Any = ()) -> Any:
    """One pass, begun now, a day between two counts."""
    return await shadow_copy.fill(
        MODEL, counted, list(refused), started=w.now, between_counts_s=86_400.0
    )


def _started(target: str, at: Any) -> tuple[Any, ...]:
    return ("row", target, "", list(at), (vi.FILL_STARTED_AT,))


def _marked(target: str) -> tuple[Any, ...]:
    return ("row", target, vi.READY, None, (vi.READY_AT,))


def _walked(target: str, shadow: str, start: Any = shadow_copy.START) -> list[tuple[Any, ...]]:
    """The events of a whole walk, re-stamp and mark of one shadow from `start`."""
    out: list[tuple[Any, ...]] = []
    if start == shadow_copy.START:
        out += [_started(target, start), ("fill", shadow, start)]
    out += [_started(target, _UPTO[0]), ("fill", shadow, _UPTO[0])]
    return [*out, _started(target, _UPTO[0]), ("restamp", shadow), _marked(target)]


async def test_a_search_reads_a_shadow_through_its_copy_once_marked_for_its_model(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def slot_vectors(spec: Any, org: str) -> dict[tuple[str, str], Any]:
        return {
            ("docs", methods.SHADOW_COPY_SLOT): index_state.SlotVectors(MODEL, 0),
            ("wiki", methods.SHADOW_COPY_SLOT): index_state.SlotVectors("older-model", 0),
        }

    monkeypatch.setattr(index_state, "slot_vectors", slot_vectors)
    values = index_state.SlotValues(
        {(ns, methods.SHADOW_COPY_SLOT): vi.READY for ns in ("docs", "wiki")}
    )
    targets = ["docs", "notes", "wiki"]
    assert await shadow_copy.filled("o", values, targets, model=MODEL) == {"docs"}
    assert await shadow_copy.filled("o", None, ["docs"], model=MODEL) == set()  # unread
    world.at_migration = False
    assert await shadow_copy.filled("o", values, targets, model=MODEL) == set()


def test_the_place_a_fill_goes_on_from() -> None:
    """A row of another model, or none, starts the walk; a `ready` row of the model needs
    no fill; an unfilled one goes on from its place."""
    at = {"value": "", "detail": {"model": MODEL, shadow_copy.CURSOR: ["doc://a", 3]}}
    assert shadow_copy.place(None, MODEL) == shadow_copy.START
    assert shadow_copy.place({"value": vi.READY, "detail": {"model": MODEL}}, MODEL) is None
    assert shadow_copy.place({"value": vi.READY, "detail": {"model": "m-1"}}, MODEL) == (
        shadow_copy.START
    )
    assert shadow_copy.place(at, MODEL) == ("doc://a", 3)
    assert shadow_copy.place(at, "m-1") == shadow_copy.START
    assert shadow_copy.place({"value": "", "detail": {"model": MODEL}}, MODEL) == (
        shadow_copy.START
    )


async def test_each_unmarked_shadow_is_filled_then_restamped_then_marked(world: _World) -> None:
    """Each statement's start is recorded on the target's row before it is sent, with the
    walk's place, the row staying unmarked, and the row says `ready` once the re-stamp is
    done."""
    counted = {("o", "docs"): 3, ("o", DOCS): 2, ("held", NOTES): 1}
    done = await _fill(world, counted, ["held"])
    assert dict(done.outcome) == {"shadow.filled": 1}
    assert not done.waiting and not done.pending
    assert world.events == _walked("docs", DOCS)
    assert set(world.tags) == {shadow_copy.QUERY_TAG}


@pytest.mark.parametrize("live, age_s", [(True, 10**6), (False, 59)])
async def test_nothing_is_filled_while_a_writer_may_still_skip_a_shadows_copy(
    world: _World, live: bool, age_s: int
) -> None:
    """While a process below the migration is live, and until a writer's fleet read kept
    from then has lapsed (its live window, then the read's life), a shadow's chunk may
    still be written with no copy row."""
    world.below_live, world.below_age_ms = live, age_s * _MS
    done = await _fill(world, {("o", DOCS): 2})
    assert done.waiting and dict(done.outcome) == {"shadow.waiting": 1}
    assert world.events == []


async def test_a_marked_shadow_is_unmarked_then_filled_again_after_a_process_below_beat(
    world: _World,
) -> None:
    """A process below the migration writes a shadow's chunks with no copy row: once one
    beat since the pass before, every marked shadow is first written unfilled, so its
    search scans its chunks, and is then walked from the start; with no such beat it is
    left alone. A process's first pass looks back a count interval."""
    world.ready("o", "docs")
    world.below_age_ms = 3600 * _MS  # an hour ago: inside the first pass's day
    assert dict((await _fill(world, {("o", DOCS): 2})).outcome) == {"shadow.filled": 1}
    assert world.events == [("row", "docs", "", None, ()), *_walked("docs", DOCS)]

    world.events.clear()
    world.now += 60
    assert dict((await _fill(world, {("o", DOCS): 2})).outcome) == {}
    assert world.events == []


async def test_a_failed_refill_is_tried_again_at_the_next_pass(world: _World) -> None:
    """The refill unmarked the row before its first statement, so a failed one leaves the
    shadow scanned and is tried again, with no new beat of a process below."""
    world.ready("o", "docs")
    world.below_age_ms = 3600 * _MS
    world.failing = {DOCS}
    done = await _fill(world, {("o", DOCS): 2})
    assert dict(done.outcome) == {"shadow.failed": 1} and done.pending
    assert world.rows[("o", "docs")]["value"] == ""

    world.failing.clear()
    world.events.clear()
    world.now += 900
    assert dict((await _fill(world, {("o", DOCS): 2})).outcome) == {"shadow.filled": 1}
    assert world.events == _walked("docs", DOCS)


async def test_a_pass_stops_at_its_budget_and_the_next_goes_on_from_the_place(
    world: _World,
) -> None:
    """The budget is checked before each statement: a shadow it stops keeps its place on
    its row, the start of the last statement it sent, and is left unfilled, and the next
    pass goes on from that place."""
    world.spend_at = 2  # the walk's last statement spends it, before the re-stamp
    done = await _fill(world, {("o", DOCS): 2, ("o", NOTES): 2})
    assert dict(done.outcome) == {"shadow.pending": 2} and done.pending
    assert world.events == [
        _started("docs", shadow_copy.START),
        ("fill", DOCS, shadow_copy.START),
        _started("docs", _UPTO[0]),
        ("fill", DOCS, _UPTO[0]),
    ]
    assert world.rows[("o", "docs")] == {
        "value": "",
        "detail": {"model": MODEL, shadow_copy.CURSOR: list(_UPTO[0])},
    }

    world.spend_at = None
    world.events.clear()
    done = await _fill(world, {("o", DOCS): 2})
    assert dict(done.outcome) == {"shadow.filled": 1} and not done.pending
    assert world.events == _walked("docs", DOCS, start=_UPTO[0])


async def test_a_stopped_pass_stops_the_fill(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(pass_context, "stop_requested", lambda: True)
    with pytest.raises(pass_context.PassStopped):
        await _fill(world, {("o", DOCS): 2})
    assert world.events == []


async def test_one_shadows_failed_fill_costs_no_other_its_fill(world: _World) -> None:
    world.failing = {DOCS}
    done = await _fill(world, {("o", DOCS): 2, ("o", NOTES): 2})
    assert dict(done.outcome) == {"shadow.failed": 1, "shadow.filled": 1} and done.pending
    assert _marked("docs") not in world.events
    assert world.events[-1] == _marked("notes")


async def test_a_pass_with_no_shadow_reads_nothing(world: _World) -> None:
    world.below_live = True  # would wait, were a shadow counted
    done = await _fill(world, {("o", "docs"): 3})
    assert dict(done.outcome) == {} and not done.waiting


async def test_a_publication_unmarks_every_shadow_and_keeps_its_times(world: _World) -> None:
    """The copy an embedding rebuild publishes holds no shadow's rows: every row that says
    `ready` or keeps a place is emptied, its fill start kept for an erasure's wait."""
    world.ready("o", "docs")
    world.rows[("o", "notes")] = {"value": "", "detail": {"model": MODEL, "cursor": ["a", 1]}}
    world.rows[("o", "wiki")] = {"value": "", "detail": {}}
    await shadow_copy.unmark(actor="process:embedding-rebuild")
    assert world.events == [("row", "docs", "", None, ()), ("row", "notes", "", None, ())]
