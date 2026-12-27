"""The fill of a derived shadow's copy and whether a search reads it
(`server/knowledge/app/shadow_copy.py`), CH-free.

A defect these fail on: a search through the copy of a shadow whose target's row does not
say `ready`, or while a process below the migration is live; a fill while such a process
is live; a filled shadow filled again with no such process since the pass before, or not
filled again after one; a statement sent before its start is recorded on the target's
row; a row marked `ready` before the re-stamp, or marked again when it already is; one
shadow's failed fill costing the others theirs; a pass outside its query tag.
"""

from __future__ import annotations

from typing import Any

import pytest

from server.core import instances, org_registry
from server.core.ch import current_query_tag
from server.core.naming import shadow_of
from server.core.vectors.index import domain as vi
from server.core.vectors.index import methods
from server.core.vectors.index import state as index_state
from server.knowledge.app import shadow_copy
from server.knowledge.domain import vector_copy

MODEL = "fake-ngram-4"
DOCS, NOTES = shadow_of("docs"), shadow_of("notes")
_MS = 1000


class _World:
    """The fleet, the beats of the processes below the migration, the target rows the pass
    reads, and what the fill, the re-stamp and the row writes did, in order."""

    def __init__(self) -> None:
        self.at_migration = True
        self.below_live = False
        self.below_age_ms = 10**12  # no process below the migration has ever beaten
        self.ready: list[tuple[str, str]] = []
        self.events: list[tuple[Any, ...]] = []
        self.failing: set[str] = set()
        self.tags: list[str] = []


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
            {"org": org, "namespace": ns, "slot": slots[0], "value": vi.READY}
            for org, ns in w.ready
        ]

    async def write_slot(spec: Any, org: str, ns: str, slot: str, value: str, **kw: Any) -> None:
        assert slot == methods.SHADOW_COPY_SLOT
        assert kw["keep"] == (vi.FILL_STARTED_AT, vi.READY_AT)
        w.events.append(("row", ns, value, kw["stamp"]))

    async def fill_shadow(org: str, shadow: str, *, model: str, width: int, started: Any) -> int:
        assert (model, width) == (MODEL, 8)
        w.tags.append(current_query_tag())
        if shadow in w.failing:
            raise RuntimeError("timeout")
        for _ in range(2):  # two statements
            await started()
            w.events.append(("fill", shadow))
        return 2

    async def restamp_shadow(org: str, shadow: str, *, model: str, started: Any) -> int:
        await started()
        w.events.append(("restamp", shadow))
        return 1

    async def copy_width() -> int:
        return 8

    monkeypatch.setattr(instances, "fleet_at_cached", fleet_at_cached)
    monkeypatch.setattr(instances, "read_below", read_below)
    monkeypatch.setattr(instances, "live_window_s", lambda: 60.0)
    monkeypatch.setattr(index_state, "read_slots", read_slots)
    monkeypatch.setattr(index_state, "write_slot", write_slot)
    monkeypatch.setattr(shadow_copy.copy_repo, "fill_shadow", fill_shadow)
    monkeypatch.setattr(shadow_copy.copy_repo, "restamp_shadow", restamp_shadow)
    monkeypatch.setattr(shadow_copy.copy_repo, "copy_width", copy_width)
    monkeypatch.setattr(shadow_copy, "get_client", lambda: object())
    monkeypatch.setattr(org_registry, "takes_work", lambda org, refused: org not in refused)
    shadow_copy.reset()
    return w


def _values(*ready: str) -> index_state.SlotValues:
    return index_state.SlotValues({(ns, methods.SHADOW_COPY_SLOT): vi.READY for ns in ready})


async def test_a_search_reads_a_shadow_through_its_copy_once_marked_and_the_fleet_at_it(
    world: _World,
) -> None:
    assert await shadow_copy.filled("o", _values("docs"), ["docs", "notes"]) == {"docs"}
    assert await shadow_copy.filled("o", None, ["docs"]) == set()  # an unread state
    world.at_migration = False
    assert await shadow_copy.filled("o", _values("docs"), ["docs"]) == set()


async def test_each_unmarked_shadow_is_filled_then_restamped_then_marked(world: _World) -> None:
    """Each statement's start is recorded on the target's row before it is sent, the row
    staying unmarked, and the row says `ready` once the re-stamp is done."""
    counted = {("o", "docs"): 3, ("o", DOCS): 2, ("held", NOTES): 1}
    done = await shadow_copy.fill(MODEL, counted, ["held"])
    assert dict(done.outcome) == {"shadow.filled": 1} and not done.waiting
    started = ("row", "docs", "", (vi.FILL_STARTED_AT,))
    assert world.events == [
        started,
        ("fill", DOCS),
        started,
        ("fill", DOCS),
        started,
        ("restamp", DOCS),
        ("row", "docs", vi.READY, (vi.READY_AT,)),
    ]
    assert world.tags == [shadow_copy.QUERY_TAG]


async def test_nothing_is_filled_while_a_process_below_the_migration_is_live(
    world: _World,
) -> None:
    world.below_live = True
    done = await shadow_copy.fill(MODEL, {("o", DOCS): 2}, [])
    assert done.waiting and dict(done.outcome) == {"shadow.waiting": 1}
    assert world.events == []


async def test_a_marked_shadow_is_filled_again_only_after_a_process_below_beat(
    world: _World,
) -> None:
    """A process below the migration writes a shadow's chunks with no copy row: a marked
    shadow is filled again while one beat since the pass before, its row kept `ready`, and
    is left alone otherwise. A process's first pass looks back a day."""
    world.ready = [("o", "docs")]
    world.below_age_ms = 3600 * _MS  # an hour ago: inside the first pass's day
    assert dict((await shadow_copy.fill(MODEL, {("o", DOCS): 2}, [])).outcome) == {
        "shadow.filled": 1
    }
    assert world.events[0] == ("row", "docs", vi.READY, (vi.FILL_STARTED_AT,))
    assert ("row", "docs", vi.READY, (vi.READY_AT,)) not in world.events

    world.events.clear()
    assert dict((await shadow_copy.fill(MODEL, {("o", DOCS): 2}, [])).outcome) == {}
    assert world.events == []


async def test_one_shadows_failed_fill_costs_no_other_its_fill(world: _World) -> None:
    world.failing = {DOCS}
    done = await shadow_copy.fill(MODEL, {("o", DOCS): 2, ("o", NOTES): 2}, [])
    assert dict(done.outcome) == {"shadow.failed": 1, "shadow.filled": 1}
    assert ("row", "docs", vi.READY, (vi.READY_AT,)) not in world.events
    assert world.events[-1] == ("row", "notes", vi.READY, (vi.READY_AT,))


async def test_a_pass_with_no_shadow_reads_nothing(world: _World) -> None:
    world.below_live = True  # would wait, were a shadow counted
    done = await shadow_copy.fill(MODEL, {("o", "docs"): 3}, [])
    assert dict(done.outcome) == {} and not done.waiting
