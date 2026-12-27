"""A source's daily decision mining budget and its mining options on the real schema.

The store's statements in-process: a source's spend of the day sums every row the
SummingMergeTree holds for it, a re-derivation's left out; a spent budget queues every
ripe pending row of the source and no other, the queued rows count in the list's and the
coverage's counts and, once queued longer than the alert days, in the gauge's count, and a
changed selection makes the rows it skipped pending again. Then over HTTP:
`knowledge.source.update` patches the stored options, refuses a field both sent and reset
and an empty exclusion list with the reset hint, and `knowledge.source.list` reports the
source's queued documents.

A defect these fail on: a sum read from one part only, a re-derivation held against the
budget, a queue that rewrites a row not yet ripe or skipped, a column a REPLACE shadows in
the filter, an age read from the said time, an update that drops a stored option.

Runs under the ClickHouse authority. Skips without LOOM_BASE_URL and LOOM_CH_HOST.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from server.knowledge.store.decision_mining import MiningRow
from tests.integration._resources import unique_org
from tests.integration._sources import CONFIG, put_source

NS = "team-mining"
NAME = "design-decks"
# A terms attestation: the Drive source is not rolling, so it may mine.
ATTESTED = {"terms_attestation": {"at": "2026-01-01T00:00:00+00:00", "sha256": "0" * 64}}


@pytest.fixture
async def connected() -> AsyncIterator[None]:
    from server.core.ch import get_client

    ch = get_client()
    await ch.connect()
    yield
    await ch.disconnect()


def _row(source_id: str, uri: str, state: str, reason: str = "", **kw: Any) -> MiningRow:
    now = datetime.now(UTC)
    return MiningRow(
        namespace=NS,
        source_id=source_id,
        doc_namespace=NS,
        source_uri=uri,
        revision="r1",
        origin="document",
        # Said long ago, as a backlog's documents are: the queue's age is not theirs.
        said_at=now - timedelta(days=40),
        ripe_at=kw.pop("ripe_at", now - timedelta(hours=1)),
        state=state,
        reason=reason,
        version=time.time_ns(),
    )


@pytest.mark.asyncio
async def test_a_source_s_spend_of_the_day_sums_its_mining_and_lineage_rows(
    control_plane_url: str, connected: None
) -> None:
    from server.knowledge.app.mining_budget import open_budgets
    from server.knowledge.store import mining_spend

    org, sid = unique_org("mspend"), str(uuid.uuid4())
    now = datetime.now(UTC)
    day = now.date()
    await mining_spend.add(org, NS, sid, mining_spend.MINING, 0.5, 2, day)
    await mining_spend.add(org, NS, sid, mining_spend.LINEAGE, 0.25, 1, day)
    await mining_spend.add(org, NS, sid, mining_spend.MINING, 0.25, 1, day)
    await mining_spend.add(org, NS, sid, "rederive", 9.0, 4, day)
    await mining_spend.add(org, NS, sid, mining_spend.MINING, 3.0, 1, day - timedelta(days=1))
    assert await mining_spend.today(org, [(NS, sid)], day) == {sid: pytest.approx(1.0)}
    budgets = await open_budgets(org, [(NS, sid, 1.5)], now)
    assert budgets[sid].left().left_usd == pytest.approx(0.5)
    budgets = await open_budgets(org, [(NS, sid, 1.0)], now)
    assert budgets[sid].left().reason == "budget"


@pytest.mark.asyncio
async def test_a_spent_budget_queues_the_ripe_pending_rows_alone(
    control_plane_url: str, connected: None
) -> None:
    from server.knowledge.store import decision_mining as store

    org, sid = unique_org("mqueue"), str(uuid.uuid4())
    now = datetime.now(UTC)
    await store.write(
        org,
        [
            _row(sid, "u1", "pending"),
            _row(sid, "u2", "pending"),
            _row(sid, "u3", "pending", ripe_at=now + timedelta(days=1)),
            _row(sid, "u4", "skipped", "not_selected"),
            _row(sid, "u5", "skipped", "machine_authored"),
        ],
    )
    await store.queue_ripe(org, sid, now, "budget", time.time_ns())
    keys = [(sid, NS, f"u{i}") for i in range(1, 6)]
    rows = await store.rows_of(org, keys)
    assert {k[2]: (r.state, r.reason) for k, r in rows.items()} == {
        "u1": ("queued", "budget"),
        "u2": ("queued", "budget"),
        "u3": ("pending", ""),
        "u4": ("skipped", "not_selected"),
        "u5": ("skipped", "machine_authored"),
    }
    assert await store.queued_counts(org, [sid]) == {sid: 2}
    counts = (await store.counts(org, [sid]))[sid]
    assert (counts.pending, counts.queued, counts.reason) == (3, 2, "budget")
    # Queued now: past the alert days only once that time has passed.
    assert await store.queued_past(org, [sid], now - timedelta(days=1)) == []
    assert await store.queued_past(org, [sid], now + timedelta(days=1)) == [sid]
    # A changed selection reopens what it skipped, and nothing else.
    await store.reopen(org, sid, ["not_selected", "excluded"], time.time_ns())
    rows = await store.rows_of(org, keys[3:])
    assert {k[2]: (r.state, r.reason) for k, r in rows.items()} == {
        "u4": ("pending", ""),
        "u5": ("skipped", "machine_authored"),
    }


def _post(url: str, op: str, body: dict[str, Any]) -> httpx.Response:
    return httpx.post(f"{url}/v1/{op}", json=body, timeout=30.0)


@pytest.mark.asyncio
async def test_an_update_patches_the_options_and_the_list_counts_the_queued(
    control_plane_url: str, ch_client: Any, connected: None
) -> None:
    from server.knowledge.store import decision_mining as store
    from server.knowledge.store import source_controls

    org, sid = unique_org("mopts"), str(uuid.uuid4())
    put_source(
        ch_client,
        {
            "org": org,
            "namespace": NS,
            "name": NAME,
            "source_id": sid,
            "kind": "gdrive",
            "config_json": json.dumps(CONFIG),
            "options_json": json.dumps({"kind_options": ATTESTED}),
            "credential_enc": "not-a-sealed-value",
            "created_by": "alice",
            "active": True,
        },
    )
    key = {"org": org, "namespace": NS, "name": NAME}

    async def stored() -> dict[str, Any]:
        row = (await source_controls.read_controls(org, NS, [NAME]))[NAME]
        return json.loads(row["mining_json"])

    out = _post(
        control_plane_url, "knowledge.source.update", {**key, "mining": {"daily_budget_usd": 5}}
    )
    assert out.status_code == 200, out.text
    rules = [{"facet": "status", "values": ["draft"]}]
    out = _post(
        control_plane_url,
        "knowledge.source.update",
        {**key, "mining": {"quiet_period_s": 600, "exclude": rules}},
    )
    assert out.status_code == 200, out.text
    assert await stored() == {"daily_budget_usd": 5.0, "quiet_period_s": 600, "exclude": rules}
    out = _post(
        control_plane_url,
        "knowledge.source.update",
        {**key, "mining": {"exclude": rules, "reset": ["exclude"]}},
    )
    assert out.status_code == 422, out.text
    assert out.json()["detail"]["reason"] == "mining_reset_conflict"
    out = _post(control_plane_url, "knowledge.source.update", {**key, "mining": {"exclude": []}})
    assert out.status_code == 422, out.text
    assert 'reset: [\\"exclude\\"]' in out.text or 'reset: ["exclude"]' in out.text
    out = _post(
        control_plane_url, "knowledge.source.update", {**key, "mining": {"reset": ["exclude"]}}
    )
    assert out.status_code == 200, out.text
    assert await stored() == {"daily_budget_usd": 5.0, "quiet_period_s": 600}

    await store.write(org, [_row(sid, "q1", "queued", "budget"), _row(sid, "q2", "pending")])
    listed = _post(control_plane_url, "knowledge.source.list", {"org": org, "namespace": NS})
    assert listed.status_code == 200, listed.text
    [entry] = [s for s in listed.json()["sources"] if s["name"] == NAME]
    assert (entry["sync"]["mining_queued"], entry["sync"]["pending_extract"]) == (1, 2)
    assert entry["sync"]["extract_error"] == "budget"
