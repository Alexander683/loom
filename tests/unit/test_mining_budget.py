"""A source's daily decision mining budget (`server.knowledge.app.mining_budget`) and the
`decision_mining` pass that keeps it: the allowance before each document, a budget of 0,
the UTC day, what a pass counts of each document's spend, the rows a spent budget queues
and the later day's pass that mines them, and the count of sources queued past the alert
days. The pass runs over the in-memory world of test_decision_mining_pass.py."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any

import pytest

from server.knowledge.app import decision_mining as dm
from server.knowledge.app import mining_budget
from server.knowledge.app.mining_budget import Allowance, TurnBudget
from server.knowledge.domain import mining
from server.knowledge.store import mining_spend
from server.memory.app.decision_extract import ExtractReport
from server.observability import metrics_gauges
from server.settings import settings
from tests.unit.ch_fake import RecordingCH
from tests.unit.test_decision_mining_pass import DECKS, NOTES, NOW, NS, ORG, _drive, _known, _World
from tests.unit.test_decision_mining_pass import world as world  # the fixture

DAY = date(2026, 3, 2)
QUEUED_PAST = metrics_gauges.DECISION_MINING_QUEUED_PAST


@pytest.fixture
def written(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """The spend rows `mining_spend.add` writes."""
    rows: list[tuple[Any, ...]] = []

    async def add(*a: Any, **_: Any) -> None:
        rows.append(a)

    monkeypatch.setattr(mining_spend, "add", add)
    return rows


def _budget(usd: float, spent: float = 0.0) -> TurnBudget:
    return TurnBudget(ORG, NS, DECKS, usd, DAY, spent)


# --- The allowance ---


def test_the_allowance_is_the_budget_less_the_day_s_spend_and_the_pass_s(
    written: list[tuple[Any, ...]],
) -> None:
    budget = _budget(1.0, spent=0.25)
    assert budget.left() == Allowance(0.75, "")
    asyncio.run(budget.record(mining_spend.MINING, 0.5, 2))
    asyncio.run(budget.record(mining_spend.LINEAGE, 0.25, 1))
    assert budget.left() == Allowance(0.0, mining.QUEUED_SPENT)
    assert written == [
        (ORG, NS, DECKS, "mining", 0.5, 2, DAY),
        (ORG, NS, DECKS, "lineage", 0.25, 1, DAY),
    ]


def test_a_budget_spent_to_the_cent_leaves_no_float_sliver(
    written: list[tuple[Any, ...]],
) -> None:
    """0.6 + 0.3 + 0.1 sums to 0.9999999999999999 in floats: no document starts on it."""
    budget = _budget(1.0, spent=0.6)
    asyncio.run(budget.record(mining_spend.MINING, 0.3, 1))
    asyncio.run(budget.record(mining_spend.LINEAGE, 0.1, 1))
    assert budget.left() == Allowance(0.0, mining.QUEUED_SPENT)


def test_a_budget_of_0_pauses_mining_whatever_was_spent() -> None:
    assert _budget(0.0).left() == Allowance(0.0, mining.QUEUED_PAUSED)
    assert _budget(0.0, spent=3.0).left().reason == mining.QUEUED_PAUSED


def test_a_spend_kind_the_budget_does_not_count_is_written_and_not_counted(
    written: list[tuple[Any, ...]],
) -> None:
    """A re-derivation's spend is booked to the source's day but never held against its
    mining budget."""
    budget = _budget(1.0)
    asyncio.run(budget.record("rederive", 5.0, 3))
    assert budget.left() == Allowance(1.0, "") and len(written) == 1
    asyncio.run(budget.record(mining_spend.MINING, 0.0, 0))  # nothing to add writes nothing
    assert len(written) == 1


def test_the_day_s_spend_is_read_for_the_budgeted_kinds_alone() -> None:
    ch = RecordingCH(strict=False)
    asyncio.run(mining_spend.today(ORG, [(NS, DECKS)], DAY, ch=ch))
    [(sql, params)] = [(c.sql, c.params) for c in ch.calls]
    assert "sum(spent_usd)" in sql and "kind IN {kinds:Array(String)}" in sql
    assert params["kinds"] == ["mining", "lineage"] and params["day"] == DAY
    assert params["keys"] == [(NS, DECKS)]


def test_the_day_is_the_utc_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails when the budget's day follows the server's zone: 23:30 at UTC-5 is the next
    UTC day."""
    late = datetime(2026, 3, 1, 23, 30, tzinfo=timezone(timedelta(hours=-5)))
    assert mining_budget.utc_day(late) == DAY
    reads = []

    async def today(org: str, keys: Any, day: date, **_: Any) -> dict[str, float]:
        reads.append((keys, day))
        return {DECKS: 0.75}

    monkeypatch.setattr(mining_spend, "today", today)
    opened = asyncio.run(
        mining_budget.open_budgets(ORG, [(NS, DECKS, 1.0), (NS, NOTES, 2.0)], late)
    )
    assert reads == [([(NS, DECKS), (NS, NOTES)], DAY)]  # one read for every source
    assert opened[DECKS].left() == Allowance(0.25, "")
    assert opened[NOTES].left() == Allowance(2.0, "")


# --- The pass ---


def _backlog(world: _World, n: int = 3) -> list[str]:
    """`n` documents written after the source's backlog is known, the last said newest."""
    _known(world)
    uris = [f"u{i}" for i in range(n)]
    for i, uri in enumerate(uris):
        world.write(uri, said=NOW - timedelta(days=n - i))
    return uris


def test_a_spent_budget_queues_the_rest_and_a_later_utc_day_mines_it(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a document past the budget is mined or dropped, when a document started
    under it is not finished (the overshoot is one document's spend), or when the next UTC
    day's pass does not mine what was queued."""
    monkeypatch.setattr(settings, "knowledge_source_mining_daily_budget_usd", 1.0)
    world.doc_usd = 0.6
    _backlog(world)
    result = world.run()
    # 0.6 spent before the second: it starts under the budget and finishes past it.
    assert world.uris_mined() == ["u2", "u1"]
    row = world.table.of("u0")
    assert (row.state, row.reason, row.tries) == ("queued", mining.QUEUED_SPENT, 0)
    assert (result.mined, result.queued, result.waiting) == (2, 1, 0)
    assert [(k, round(usd, 6), calls) for _o, _n, _s, k, usd, calls, _d in world.spend] == [
        ("mining", 0.6, 2),
        ("mining", 0.6, 2),
    ]
    # The source's spend of the day is read once for the pass.
    assert len(world.spend_reads) == 1
    world.run()  # the same day: nothing more is mined, and the row stays queued
    assert world.uris_mined() == ["u2", "u1"] and world.table.of("u0").state == "queued"
    world.shift = timedelta(days=1)
    world.run()
    assert world.uris_mined() == ["u2", "u1", "u0"]
    assert {r.state for r in world.table.rows.values()} == {"mined"}


def test_a_document_s_mining_and_lineage_spend_count_before_the_next_document(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the lineage calls are left out of the budget, or booked under mining:
    counting 0.2 of each document's 0.5, the pass would mine all three."""
    monkeypatch.setattr(settings, "knowledge_source_mining_daily_budget_usd", 0.9)
    world.doc_usd = 0.5
    world.answer = lambda uri: ExtractReport(uri, False, lineage_usd=0.3, lineage_calls=1)
    _backlog(world)
    world.run()
    assert world.uris_mined() == ["u2", "u1"]
    assert world.table.of("u0").state == "queued"
    booked = [(k, round(usd, 6), calls) for _o, _n, _s, k, usd, calls, _d in world.spend]
    assert booked == [("mining", 0.2, 1), ("lineage", 0.3, 1)] * 2


def test_a_spend_row_that_cannot_be_written_still_holds_the_pass_to_the_budget(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_source_mining_daily_budget_usd", 1.0)
    world.doc_usd = 0.6
    world.spend_fails = RuntimeError("spend table unwritable")
    _backlog(world)
    result = world.run()
    assert world.uris_mined() == ["u2", "u1"] and world.table.of("u0").state == "queued"
    assert result.errors == [] and world.spend == []


def test_a_source_s_own_budget_overrides_the_deployment_s(world: _World) -> None:
    world.doc_usd = 0.6
    world.controls_of(world.sources[0], '{"daily_budget_usd": 0.5}')
    _backlog(world)
    world.run()
    assert world.uris_mined() == ["u2"]
    assert {world.table.of(u).state for u in ("u1", "u0")} == {"queued"}


def test_a_budget_of_0_queues_every_ripe_row_paused_and_mines_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every ripe pending row of the source is queued, those the batch did not choose
    included, so the queued count holds them all; a paused source is not counted as one
    waiting past the alert days."""
    monkeypatch.setattr(dm, "BATCH", 2)
    world.controls_of(world.sources[0], '{"daily_budget_usd": 0}')
    _backlog(world)
    result = world.run()
    assert world.mined == [] and result.queued == 2
    assert {(r.state, r.reason) for r in world.table.rows.values()} == {
        ("queued", mining.QUEUED_PAUSED)
    }
    counts = asyncio.run(dm.store.counts(ORG, [DECKS]))
    assert (counts[DECKS].queued, counts[DECKS].pending) == (3, 3)
    world.shift = timedelta(days=settings.knowledge_mining_queue_alert_days + 1)
    world.run()
    assert world.mined == [] and world.pass_counts[QUEUED_PAST] == 0


def test_the_cap_and_the_holds_are_checked_before_the_budget(world: _World) -> None:
    world.controls_of(world.sources[0], '{"daily_budget_usd": 0}')
    world.over_cap = {(ORG, NS)}
    _backlog(world)
    world.run()
    assert {(r.state, r.reason) for r in world.table.rows.values()} == {("waiting", "over_cap")}


def test_the_gauge_counts_the_sources_queued_for_a_spent_budget_past_the_alert_days(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when the age is read from when a document was said (a backlog's documents are
    queued long after), or when a source keeps counting once its rows are mined."""
    monkeypatch.setattr(settings, "knowledge_source_mining_daily_budget_usd", 1.0)
    world.doc_usd = 0.6
    _known(world)
    for i in range(3):  # said long ago: their age is not the queue's
        world.write(f"old{i}", said=NOW - timedelta(days=32 - i))
    world.run()
    assert world.table.of("old0").state == "queued"
    assert world.pass_counts[QUEUED_PAST] == 0
    # Past the alert days, on a day whose budget is spent already: the row stays queued.
    world.shift = timedelta(days=settings.knowledge_mining_queue_alert_days + 1)
    for later in (0, 1):
        day = (datetime.now(UTC) + world.shift + timedelta(days=later)).date()
        world.spend.append((ORG, NS, DECKS, "mining", 5.0, 1, day))
    world.run()
    assert world.table.of("old0").state == "queued"
    assert world.pass_counts[QUEUED_PAST] == 1
    # A day with budget left mines it, and the source stops counting.
    world.shift += timedelta(days=2)
    world.run()
    assert world.table.of("old0").state == "mined"
    assert world.pass_counts[QUEUED_PAST] == 0


def test_a_queued_count_that_cannot_be_read_publishes_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unread(*_a: Any, **_k: Any) -> list[str]:
        raise RuntimeError("table unreadable")

    monkeypatch.setattr(dm.store, "queued_past", unread)
    _backlog(world, 1)
    result = world.run()
    assert world.uris_mined() == ["u0"]
    assert QUEUED_PAST not in world.pass_counts
    assert result.errors == ["queued_past RuntimeError"]


def test_every_source_of_a_pass_has_its_own_budget(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "knowledge_source_mining_daily_budget_usd", 1.0)
    world.doc_usd = 0.6
    notes = _drive("notes", NOTES)
    world.sources.append(notes)
    _known(world)
    for i in range(3):
        world.write(f"d{i}", said=NOW - timedelta(days=3 - i))
        world.write(f"n{i}", src=notes, said=NOW - timedelta(days=3 - i))
    world.run()
    assert sorted(world.uris_mined()) == ["d1", "d2", "n1", "n2"]
    assert world.table.of("d0").state == world.table.of("n0", NOTES).state == "queued"
    assert world.spend_reads[-1][1] == sorted([(NS, DECKS), (NS, NOTES)])
