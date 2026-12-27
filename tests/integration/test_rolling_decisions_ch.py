# ruff: noqa: F811 — the fixtures are imported and named in signatures
"""A rolling source's decisions on the real schema, from its add to their purge.

Over the real HTTP router in this process (`tests/integration/_archived.py`), the add's
probe answered in-process: a shared Drive source added while its origin is among the
deployment's default origins stores decision mining off, its answer naming the rolling
default with no setting, and `inspect` shows the rolling reason and flag; an admin's
update turns it on, records when, and reads as the admin's.

In-process, the decision mining worker's pass over a fresh copy of a source mining is on
for: it records the copy's revision in the source's sync state before it mines it, a sweep
stamps none of the decisions before that revision comes due and every one once it has
(the sweep's clock moved), and the cascade leaves no row of them in any table of the purge
and no quote of the copy on their edges, while the copy is still inside its window.

In-process, on copies derived long enough ago that their decisions are due, while the
copies are still inside their window: the rolling sweep stamps a decision a person pinned
and one nobody confirmed, and the cascade leaves no row or vector of either and no row of
a person's note declared derived from the pinned one. A source with a terms attestation is
not rolling: the sweep stamps nothing, and the two decisions and the note stay.

A defect these fail on: a listed origin that turns a rolling source on, a reason or flag
the view drops, a range the worker does not record on the real schema or records after it
mines, a decision the terms cause keeps because a person confirmed it, a row derived from a
purged decision left behind, and an attested source's rows removed.

Skips without LOOM_CH_HOST.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest

from server.knowledge.domain import rolling
from server.knowledge.domain.sources import SYNC_WORKER_ACTOR, source_tag
from server.knowledge.store import documents
from server.knowledge.store import sources as sources_store
from server.memory.app import decision_cascade
from server.memory.domain.provenance import pipeline_actor
from tests.integration import _lineage as lineage
from tests.integration._archived import post, served  # noqa: F401 — fixture reuse
from tests.integration._in_process import stores
from tests.integration._resources import unique_org
from tests.integration._sources import CONFIG
from tests.integration.test_decision_purge import _derived_left, _ids_left, _link, _settle_jobs
from tests.integration.test_rolling_decisions import LAUNCH, PRICING, WINDOW, _mined, _source
from tests.integration.test_rolling_sources import NAME, _copy, _now, _sweep

SETTING = "knowledge_mine_decisions_default_origins"
NOTE = "note:launch-slip"


async def test_a_rolling_add_stores_mining_off_despite_a_listed_origin_and_an_admin_turns_it_on(
    served: Any, mint_test_token: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.app import source_probes
    from server.settings import settings

    monkeypatch.setattr(
        source_probes, "probe", AsyncMock(return_value=source_probes.Probe(documents=0, items=[]))
    )
    monkeypatch.setattr(settings, SETTING, "document")
    org, ns = unique_org("rolling-mining"), f"team-{uuid.uuid4().hex[:6]}"
    admin = mint_test_token(org=org, namespaces=["*"], roles=["org_admin", "admin", "writer"])
    at = {"org": org, "namespace": ns}
    r = await post(served, admin, "namespace.register", {**at, "owner_email": ""})
    assert r.status_code == 200, r.text[:300]

    add = {**at, "name": NAME, "kind": "gdrive", "config": CONFIG, "credential": "{}"}
    r = await post(served, admin, "knowledge.source.add", add)
    assert r.status_code == 200, r.text[:300]
    added = r.json()
    assert added["mining_origin"] == "document"
    assert [
        (a["served"], a.get("setting"), a["reason"])
        for a in added.get("applied") or ()
        if a["field"] == "mine_decisions"
    ] == [(False, None, "rolling")]

    async def view() -> tuple[Any, ...]:
        r = await post(served, admin, "knowledge.source.inspect", {**at, "name": NAME})
        assert r.status_code == 200, r.text[:300]
        shown = r.json()["mining"]
        return shown["mine_decisions"], shown["default_reason"], shown.get("rolling", False)

    assert await view() == (False, "rolling", True)
    r = await post(
        served, admin, "knowledge.source.update", {**at, "name": NAME, "mine_decisions": True}
    )
    assert r.status_code == 200, r.text[:300]
    assert r.json()["mining_enabled_at"]
    assert await view() == (True, "set_by_admin", True)


@pytest.fixture
async def in_process(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """The case's in-process store calls, on the loop the tests share, with the decision
    cascade on and the fake model chosen."""
    from server.settings import Settings, settings

    monkeypatch.setattr(settings, "decision_cascade_enabled", True)
    monkeypatch.setattr(settings, "llm_provider", "fake")
    monkeypatch.setattr(Settings, "llm_provider_inferred", lambda self: False)
    async with stores():
        yield


async def _decision(org: str, ns: str, uri: str, outcome: str, *, pinned: bool) -> str:
    """A decision the extractor mined from the copy at `uri`, revision 1, pinned by a
    person when `pinned`: its key."""
    section = uri.rsplit("/", 2)[-2]
    key = await lineage.record_as_extractor(
        org, ns, f"knowledge:{ns}/{uri}#{section}", f"{section} plan", outcome
    )
    tags = {"_tags": [source_tag(NAME)]}
    await lineage.record_mined(org, ns, key, ns, uri, section, outcome, tags)
    if pinned:
        await lineage.pin(org, ns, key)
    return key


async def _decisions_and_note(org: str, ns: str) -> dict[str, str]:
    """A pinned decision of the launch copy, an unconfirmed one of the pricing copy, and a
    person's note declared derived from the pinned one: each decision's memory id by key."""
    from server.memory.api.models_crud import MemorySetInput
    from server.memory.app.write import handle_memory_set

    pinned = await _decision(org, ns, LAUNCH, "We launch in the second week.", pinned=True)
    await _decision(org, ns, PRICING, "The price stays at the list price.", pinned=False)
    with lineage.as_person(org, [ns], lineage.ANA):
        await handle_memory_set(
            MemorySetInput(
                org=org,
                namespace=ns,
                agent="agent-x",
                memory_key=NOTE,
                value="The launch review moves with the launch.",
            )
        )
    await _link(org, ns, [NOTE], pinned)
    await lineage.projected(org, ns)
    return {k: str(r["memory_id"]) for k, r in (await lineage.rows(org, ns)).items()}


async def _cascade(org: str, ns: str) -> None:
    await _settle_jobs(org)
    await lineage.projected(org, ns)
    await decision_cascade.cascade_namespace(org, ns, [ns], Counter())


async def _cascaded(org: str, ns: str, keys: Any) -> list[dict[str, Any]]:
    """The cascade run on the namespace until every edge of `keys` is deleted, at most 60
    times; those edges."""
    for _ in range(60):
        await _cascade(org, ns)
        edges = [e for e in await lineage.edges(org, namespace=ns) if e["memory_key"] in keys]
        if {e["state"] for e in edges} == {"deleted"}:
            break
        await asyncio.sleep(0.5)
    return edges


async def _sync_copy(org: str, ns: str, uri: str, derived: datetime) -> int:
    """The source's copy at `uri` of a document of two decisions, derived at `derived`, as
    the sync worker writes it: its revision."""
    from server.knowledge.api.models_knowledge import KnowledgeUpsertInput
    from server.knowledge.app.writes import handle_knowledge_upsert

    with pipeline_actor(SYNC_WORKER_ACTOR):
        out = await handle_knowledge_upsert(
            KnowledgeUpsertInput(
                org=org,
                namespace=ns,
                source_uri=uri,
                content=lineage.DOC,
                title="Storage",
                tags=["source-kind:design_doc", source_tag(NAME)],
                metadata={
                    "source_kind": "gdrive",
                    "source_name": NAME,
                    "source_revision": "2026-01-01T00:00:00.000Z",
                    "ingested_from": f"file-{uuid.uuid4().hex[:8]}",
                    "source_terms": rolling.TERMS,
                    "derived_at": derived.isoformat(),
                },
                source_class="imported",
            ),
            review_route="internal:source-sync",
        )
    assert out.written, out
    await lineage.projected(org, ns)
    return int(out.revision)


async def test_the_worker_records_a_copy_s_range_before_mining_and_its_decisions_purge_when_due(
    in_process: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from server.knowledge.app import decision_mining, rolling_sweep

    org, ns = unique_org("rolldec"), f"rd-{uuid.uuid4().hex[:6]}"
    now = _now()
    src = await _source(
        org,
        ns,
        kind_options={rolling.DAYS_KEY: WINDOW.days},
        mining_enabled_at=(now - timedelta(days=1)).isoformat(),
    )
    derived = now - timedelta(hours=1)
    revision = await _sync_copy(org, ns, LAUNCH, derived)

    result = decision_mining.MiningPassResult()
    ready = await decision_mining.discover(
        org, await decision_mining.mining_sources(org, [src]), result
    )
    await decision_mining.mine_batch(org, ready, decision_mining.PassClock.starting(300), result)
    assert (result.mined, result.errors) == (1, []), result
    states = await sources_store.read_states(org, ns, {NAME: src.source_id}, maps=True)
    mined = json.loads(states[NAME]["detail"])[rolling.MINED_KEY]
    assert rolling.mined_ranges(mined[LAUNCH]) == [rolling.Mined(revision, revision, derived)]
    ids = {k: str(r["memory_id"]) for k, r in (await lineage.rows(org, ns)).items()}
    assert ids
    edges = [e for e in await lineage.edges(org, namespace=ns) if e["memory_key"] in ids]
    assert {(e["source_uri"], e["doc_revision"], e["state"]) for e in edges} == {
        (LAUNCH, revision, "live")
    }

    # Before the revision comes due, a sweep stamps none of them.
    assert (await _sweep(src)).decisions_marked == 0
    due = rolling.decision_due(derived, WINDOW)
    monkeypatch.setattr(rolling_sweep, "utc_now", lambda: due + timedelta(minutes=5))
    assert (await _sweep(src)).decisions_marked == len(ids)
    edges = await _cascaded(org, ns, ids)
    assert {(e["state"], e["cause"], e["quotes"]) for e in edges} == {
        ("deleted", "rolling_expired", "[]")
    }
    assert set(await lineage.rows(org, ns)).isdisjoint(ids)
    for key, memory_id in ids.items():
        assert await _ids_left(org, ns, key, [memory_id]) == {}
    assert due + timedelta(minutes=5) < derived + WINDOW.expire_age
    assert await documents.get_one(org, ns, LAUNCH) is not None


async def test_a_due_window_purges_a_confirmed_and_an_unconfirmed_decision_and_what_derives(
    in_process: None,
) -> None:
    org, ns = unique_org("rolldec"), f"rd-{uuid.uuid4().hex[:6]}"
    now = _now()
    # Their decisions came due a few minutes ago: 42 hours after the copies were derived.
    derived = now - (WINDOW.expire_age - rolling.DECISION_LEAD) - timedelta(minutes=5)
    src = await _source(
        org,
        ns,
        kind_options={rolling.DAYS_KEY: WINDOW.days},
        mining_enabled_at=(now - timedelta(days=9)).isoformat(),
        state={rolling.MINED_KEY: _mined(launch=derived, pricing=derived)},
    )
    await _copy(org, ns, LAUNCH, derived=derived)
    await _copy(org, ns, PRICING, derived=derived)
    ids = await _decisions_and_note(org, ns)
    assert len(ids) == 2

    tally = await _sweep(src)
    assert tally.decisions_marked == 2
    edges = await _cascaded(org, ns, ids)
    assert sorted((e["memory_key"], e["state"], e["cause"]) for e in edges) == sorted(
        (key, "deleted", "rolling_expired") for key in ids
    )
    assert set(await lineage.rows(org, ns)).isdisjoint(ids)
    for key, memory_id in ids.items():
        assert await _ids_left(org, ns, key, [memory_id]) == {}
    assert await _derived_left(org, ns, [NOTE]) == {}
    # All of it while the copies are inside their window, which the sweep left in place.
    assert _now() < derived + WINDOW.expire_age
    for uri in (LAUNCH, PRICING):
        assert await documents.get_one(org, ns, uri) is not None


async def test_an_attested_source_keeps_its_decisions_and_what_derives(in_process: None) -> None:
    org, ns = unique_org("rolldec"), f"rd-{uuid.uuid4().hex[:6]}"
    attested = {rolling.ATTESTATION_KEY: {"at": _now().isoformat(), "sha256": "0" * 64}}
    src = await _source(org, ns, kind_options=attested)
    assert rolling.rolling_of(src) is None
    derived = _now() - timedelta(days=WINDOW.days + 1)
    await _copy(org, ns, LAUNCH, derived=derived)
    await _copy(org, ns, PRICING, derived=derived)
    ids = await _decisions_and_note(org, ns)

    tally = await _sweep(src)
    assert tally.decisions_marked == 0
    await _cascade(org, ns)
    edges = [e for e in await lineage.edges(org, namespace=ns) if e["memory_key"] in ids]
    assert sorted((e["memory_key"], e["state"], e["cause"]) for e in edges) == sorted(
        (key, "live", "") for key in ids
    )
    rows = await lineage.rows(org, ns)
    assert all(rows[key]["tombstoned_at"] is None for key in ids)
    assert await _derived_left(org, ns, [NOTE])
