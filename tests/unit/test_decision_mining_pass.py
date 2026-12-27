"""The `decision_mining` worker's pass (`server.knowledge.app.decision_mining`) over an
in-memory registry, document store, turn maps and mining table: what discovery finds and
backfills, which rows a pass mines, in which order and under which bounds, and what it
records for the rest."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from server.core import leases
from server.core.errors import ModelCallRefused, OverloadedError
from server.knowledge.app import decision_mining as dm
from server.knowledge.domain import failures, mining
from server.knowledge.domain import source_controls as controls_domain
from server.knowledge.domain.sources import (
    MIRRORED_ACCESS,
    NAMESPACE_ACCESS,
    SYNC_WORKER_ACTOR,
    KnowledgeSource,
    copy_tag,
    turn_lease_name,
)
from server.knowledge.store import decision_mining as mining_store
from server.knowledge.store import source_controls as controls_store
from server.knowledge.store.decision_mining import MiningRow
from server.memory.app.decision_extract import ExtractReport
from server.settings import settings
from server.workers import pass_context
from tests.unit.test_knowledge_sources import ATTESTED, FOLDER
from tests.unit.test_source_uri_prefix import _assigned

ORG = "acme"
NS = "docs"
DECKS = "00000000-0000-4000-8000-0000000000d1"
NOTES = "00000000-0000-4000-8000-0000000000d2"
CHAT = "00000000-0000-4000-8000-0000000000c1"
NOW = datetime.now(UTC)
_META = (
    "source_revision",
    "text_sha256",
    "source_item_type",
    "ingested_format",
    "source_kind",
    "source_created_at",
    "source_modified_at",
    "derived_at",
)


def _drive(name: str = "decks", source_id: str = DECKS, **kw: Any) -> KnowledgeSource:
    """A Drive source holding a terms attestation: not rolling, so its switch decides."""
    return KnowledgeSource(
        org=kw.pop("org", ORG),
        namespace=NS,
        name=name,
        kind="gdrive",
        source_id=source_id,
        config={"folder_ids": [FOLDER]},
        kind_options=kw.pop("kind_options", ATTESTED),
        **kw,
    )


def _chat() -> KnowledgeSource:
    return KnowledgeSource(org=ORG, namespace=NS, name="chat", kind="slack", source_id=CHAT)


class _Table:
    """`loom.decision_mining` read FINAL: the newest version of each key."""

    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str, str], MiningRow] = {}
        self.ripe_reads = 0

    async def rows_of(self, org: str, keys: Any, **_: Any) -> dict[Any, MiningRow]:
        return {k: r for k in keys if (r := self.rows.get((org, *k))) is not None}

    async def write(self, org: str, rows: Any, **_: Any) -> None:
        for r in rows:
            held = self.rows.get((org, *r.key))
            if held is None or r.version >= held.version:
                self.rows[(org, *r.key)] = r

    async def ripe_batch(
        self, org: str, ids: Any, now: datetime, limit: int, **_: Any
    ) -> list[MiningRow]:
        self.ripe_reads += 1
        found = sorted(
            (
                r
                for (o, *_k), r in self.rows.items()
                if o == org
                and r.source_id in ids
                and r.state in mining_store.OPEN_STATES
                and r.ripe_at <= now
            ),
            key=lambda r: (r.source_id, -r.said_at.timestamp(), r.doc_namespace, r.source_uri),
        )
        per: dict[str, int] = {}
        out = []
        for r in found:
            per[r.source_id] = per.get(r.source_id, 0) + 1
            if per[r.source_id] <= limit:
                out.append(r)
        return out

    async def forget(self, org: str, ns: str, uris: Any, **_: Any) -> None:
        for key in [k for k in self.rows if k[0] == org and k[2] == ns and k[3] in uris]:
            del self.rows[key]

    async def counts(self, org: str, ids: Any, **_: Any) -> dict[str, mining_store.Counts]:
        out = {}
        for sid in ids:
            rows = [r for (o, s, *_k), r in self.rows.items() if o == org and s == sid]
            if rows:
                out[sid] = mining_store.Counts(
                    pending=sum(r.state in mining_store.OPEN_STATES for r in rows),
                    mined=sum(r.state == "mined" for r in rows),
                    held_notice=sum(r.reason == "pending_notice" for r in rows),
                    held_no_entry=sum(r.reason == "no_entry" for r in rows),
                    queued=sum(r.state == "queued" for r in rows),
                )
        return out

    def _rewrite(self, org: str, sid: str, match: Any, version: int, **change: Any) -> None:
        for key, r in list(self.rows.items()):
            if key[:2] == (org, sid) and match(r):
                self.rows[key] = dataclasses.replace(
                    r, version=max(r.version + 1, version), **change
                )

    async def queue_ripe(
        self, org: str, sid: str, now: datetime, reason: str, version: int, **_: Any
    ) -> None:
        self._rewrite(
            org,
            sid,
            lambda r: r.state == "pending" and r.ripe_at <= now,
            version,
            state="queued",
            reason=reason,
        )

    async def reopen(self, org: str, sid: str, reasons: Any, version: int, **_: Any) -> None:
        self._rewrite(
            org,
            sid,
            lambda r: r.state == "skipped" and r.reason in reasons,
            version,
            state="pending",
            reason="",
        )

    async def queued_past(self, org: str, ids: Any, before: datetime, **_: Any) -> list[str]:
        cut = int(before.timestamp() * 1_000_000) * 1_000
        oldest: dict[str, int] = {}
        for (o, sid, *_k), r in self.rows.items():
            if o == org and sid in ids and (r.state, r.reason) == ("queued", mining.QUEUED_SPENT):
                oldest[sid] = min(oldest.get(sid, r.version), r.version)
        return sorted(sid for sid, v in oldest.items() if v < cut)

    def of(self, uri: str, source_id: str = DECKS) -> MiningRow:
        return self.rows[(ORG, source_id, NS, uri)]


class _World:
    def __init__(self) -> None:
        self.sources: list[KnowledgeSource] = [_drive()]
        self.controls: dict[tuple[str, str], dict[str, Any]] = {}
        self.docs: dict[tuple[str, str], dict[str, Any]] = {}
        self.said: dict[tuple[str, str, int], datetime] = {}
        self.states: dict[str, dict[str, str]] = {}
        self.follow: dict[str, dict[str, Any]] = {}
        self.table = _Table()
        self.cursor: dict[str, Any] = {}
        # Each write's version, as the store's: nanoseconds of the wall clock.
        self.clock = 0
        self.fleet = True
        self.busy: set[str] = set()
        self.off: Any = frozenset()
        self.no_model = ""
        self.over_cap: set[tuple[str, str]] = set()
        self.answer: Any = None  # a report, a callable making one, or an exception
        self.mined: list[tuple[str, str, Any]] = []
        # Each run's `rolling_ok`, every lease taken and those held now, by name, and the
        # name of each sync state written.
        self.rolling_ok: list[bool] = []
        self.leased: list[str] = []
        self.holding: set[str] = set()
        self.state_writes: list[str] = []
        # Source id -> its registration as `current_native_source` and `get_source` read it
        # now (None once removed), else the one the pass read; whether the namespace's
        # sources lease is busy, and how many times it was taken.
        self.fresh: dict[str, KnowledgeSource | None] = {}
        self.sources_busy = False
        self.sources_leases = 0
        self.scans: list[dict[str, Any]] = []
        self.pages: list[tuple[str, str]] = []
        self.cost_rows: list[dict[str, Any]] = []
        self.gauge: list[tuple[int, int]] = []
        self.running = 0
        self.most = 0
        self.gate: asyncio.Event | None = None
        # What each document's run spends, as its calls' accumulator totals it.
        self.doc_usd = 0.0
        # (org, namespace, source id, kind, usd, calls, day) for each spend row written.
        self.spend: list[tuple[str, str, str, str, float, int, Any]] = []
        self.spend_fails: Exception | None = None
        self.spend_reads: list[tuple[Any, list[tuple[str, str]]]] = []
        # (document namespace, address) -> facet -> values.
        self.facets: dict[tuple[str, str], dict[str, list[str]]] = {}
        self.facet_reads: list[str] = []
        self.pass_counts: dict[str, int] = {}
        # How far the clock the pass reads is past the wall clock.
        self.shift = timedelta(0)

    def write(
        self,
        uri: str,
        *,
        src: KnowledgeSource | None = None,
        said: datetime | None = None,
        revision: str = "r1",
        item_type: str = "other_document",
        actor: str = SYNC_WORKER_ACTOR,
        **kw: Any,
    ) -> None:
        """A write of the document at `uri` by `src` (the first source by default)."""
        src = src or self.sources[0]
        self.clock = max(self.clock + 1, time.time_ns())
        before = self.docs.get((src.namespace, uri))
        self.docs[(src.namespace, uri)] = {
            "source_uri": uri,
            "version": self.clock,
            "revision": (before["revision"] + 1) if before else 1,
            "tags": [copy_tag(src)],
            "actor": actor,
            "author_kind": kw.pop("author_kind", ""),
            "ingested_at": NOW,
            "gone": kw.pop("gone", False),
            "live": kw.pop("searchable", True),
            "source_revision": revision,
            "source_item_type": item_type,
            "source_modified_at": (said or NOW - timedelta(days=1)).isoformat(),
            **kw,
        }

    def remove(self, uri: str) -> None:
        self.clock = max(self.clock + 1, time.time_ns())
        self.docs[(NS, uri)] = {**self.docs[(NS, uri)], "gone": True, "version": self.clock}

    def controls_of(self, src: KnowledgeSource, mining_json: str) -> None:
        controls = dataclasses.replace(
            controls_domain.defaults(src.kind, src.source_id), mining_json=mining_json
        )
        self.controls[(src.namespace, src.name)] = controls_store.controls_row(
            src, controls, "", actor="human:ana@acme.com", version=1
        )

    def run(self, deadline_s: float = 600.0) -> dm.MiningPassResult:
        return asyncio.run(dm.run_pass(deadline_s=deadline_s))

    def uris_mined(self) -> list[str]:
        return [uri for uri, _, _ in self.mined]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> _World:
    from server.erasure.app import speaker_saga
    from server.knowledge.app import slack_sources
    from server.knowledge.app import sources as source_ops
    from server.llm import customer
    from server.memory.app import decision_extract
    from server.memory.domain.provenance import pipeline_actor_var
    from server.observability import budget, cost_accumulator, events, metrics
    from server.workers import cost_event

    w = _World()
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(dm, "_HELD", dm.Held())

    async def fleet(migration: int) -> bool:
        assert migration == mining.DECISION_MINING_MIGRATION
        return w.fleet

    async def refused() -> list[str]:
        return []

    async def active() -> list[KnowledgeSource]:
        return list(w.sources)

    async def get_source(org: str, ns: str, name: str) -> KnowledgeSource | None:
        src = next((s for s in w.sources if (s.org, s.namespace, s.name) == (org, ns, name)), None)
        return None if src is None else w.fresh.get(src.source_id, src)

    async def controls_across(org: str, keys: Any, **_: Any) -> dict[Any, Any]:
        return {k: dict(w.controls[k]) for k in keys if k in w.controls}

    async def controls_of(org: str, ns: str, names: Any, **_: Any) -> dict[str, Any]:
        return {n: dict(w.controls[(ns, n)]) for n in names if (ns, n) in w.controls}

    @contextlib.asynccontextmanager
    async def lease(name: str, **_: Any) -> AsyncIterator[Any]:
        if name in w.busy:
            raise leases.LeaseBusy(name)
        w.leased.append(name)
        w.holding.add(name)
        try:
            yield SimpleNamespace(held=True)
        finally:
            w.holding.discard(name)

    class _Cursor:
        def __init__(self, name: str) -> None:
            self.name = name

        async def read(self) -> dict[str, Any]:
            return json.loads(json.dumps(w.cursor.get(self.name, {})))

        async def write(self, value: dict[str, Any]) -> None:
            w.cursor[self.name] = json.loads(json.dumps(value))

    async def written_since(org: str, version: int, *, limit: int, namespaces: Any) -> Any:
        w.scans.append({"version": version, "limit": limit, "namespaces": namespaces})
        found = sorted(
            (d["version"], ns, uri)
            for (ns, uri), d in w.docs.items()
            if d["version"] > version and ns in namespaces
        )
        return [(ns, uri, v) for v, ns, uri in found[:limit]]

    async def heads(org: str, ns: str, uris: Any, *, searchable: bool = False) -> list[Any]:
        out = []
        for uri in uris:
            d = w.docs.get((ns, uri))
            if d is not None:
                meta = {k: str(d.get(k, "")) for k in _META}
                live = bool(d["live"]) and not d["gone"] if searchable else False
                out.append({**d, **meta, "searchable": live})
        return out

    async def last_said(org: str, keys: Any) -> dict[Any, datetime]:
        return {k: w.said[k] for k in keys if k in w.said}

    async def page_addresses(org: str, ns: str, tag: str, after: str, page: int) -> list[str]:
        w.pages.append((tag, after))
        return sorted(
            uri
            for (n, uri), d in w.docs.items()
            if n == ns and tag in d["tags"] and uri > after and not d["gone"]
        )[:page]

    async def read_states(org: str, ns: str, names: Any, **_: Any) -> dict[str, Any]:
        return {n: dict(w.states[n]) for n in names if n in w.states}

    async def write_state(org: str, ns: str, name: str, **kw: Any) -> None:
        w.state_writes.append(name)
        w.states[name] = {"state_value": kw["state_value"], "detail": json.dumps(kw["detail"])}

    @contextlib.asynccontextmanager
    async def sources_lease(org: str, ns: str, **_: Any) -> AsyncIterator[None]:
        if w.sources_busy:
            raise OverloadedError("another write of the namespace's sources held the lease")
        w.sources_leases += 1
        yield

    async def current(src: KnowledgeSource) -> KnowledgeSource | None:
        return w.fresh.get(src.source_id, src)

    async def follow(org: str, ns: str, srcs: Any) -> dict[str, Any]:
        return {s.source_id: w.follow[s.source_id] for s in srcs if s.source_id in w.follow}

    async def switched_off() -> frozenset[str]:
        if isinstance(w.off, Exception):
            raise w.off
        return w.off

    async def extract(org: str, ns: str, uri: str, **kw: Any) -> ExtractReport:
        assert kw["notice_checked"] and kw["may_write"]() and not kw["dry_run"]
        w.mined.append((uri, pipeline_actor_var.get(), customer.attribution()))
        w.rolling_ok.append(kw["rolling_ok"])
        w.running += 1
        w.most = max(w.most, w.running)
        try:
            if w.gate is not None:
                await w.gate.wait()
            cost_accumulator.report_llm("m", 10, 5)
            if w.doc_usd:
                cost_accumulator.report_charge("m", w.doc_usd)
        finally:
            w.running -= 1
        answer = w.answer
        if isinstance(answer, Exception):
            raise answer
        report = answer(uri) if callable(answer) else answer
        return report or ExtractReport(uri, False)

    async def over(org: str, ns: str, **kw: Any) -> bool:
        return (org, ns) in w.over_cap

    class _Emitter:
        async def flush_now(self) -> None:
            return None

    def cost(**kw: Any) -> None:
        w.cost_rows.append(kw)

    async def after_mined(*a: Any) -> None:
        return None

    async def spend_today(org: str, keys: Any, day: Any, **_: Any) -> dict[str, float]:
        w.spend_reads.append((day, sorted(keys)))
        out: dict[str, float] = {}
        for o, ns, sid, kind, usd, _calls, d in w.spend:
            if (o, d) == (org, day) and (ns, sid) in keys and kind in dm.mining_spend.BUDGETED:
                out[sid] = out.get(sid, 0.0) + usd
        return out

    async def spend_add(
        org: str, ns: str, sid: str, kind: str, usd: float, calls: int, day: Any, **_: Any
    ) -> None:
        if w.spend_fails is not None:
            raise w.spend_fails
        w.spend.append((org, ns, sid, kind, usd, calls, day))

    async def items_facets(org: str, items: Any, *, limit: int, field: str, **_: Any) -> Any:
        w.facet_reads.append(field)
        return {i: {field: w.facets[i][field]} for i in items if field in w.facets.get(i, {})}

    def pass_count(gauge: str, n: int) -> None:
        w.pass_counts[gauge] = n

    store = dm.source_store
    for target, name, fn in [
        (dm.instances, "fleet_at_cached", fleet),
        (dm.org_registry, "work_refused", refused),
        (store, "all_active_sources", active),
        (store, "get_source", get_source),
        (store, "page_addresses", page_addresses),
        (store, "read_states", read_states),
        (store, "write_state", write_state),
        (controls_store, "read_controls_across", controls_across),
        (controls_store, "read_controls", controls_of),
        (leases, "cluster_lease", lease),
        (dm, "_cursor", lambda org: _Cursor(f"discovery/{org}")),
        (dm.documents, "written_since", written_since),
        (dm.documents, "mining_heads", heads),
        (dm.discussion_turns, "last_said", last_said),
        (mining_store, "rows_of", w.table.rows_of),
        (mining_store, "write", w.table.write),
        (mining_store, "ripe_batch", w.table.ripe_batch),
        (mining_store, "forget", w.table.forget),
        (mining_store, "counts", w.table.counts),
        (mining_store, "queue_ripe", w.table.queue_ripe),
        (mining_store, "reopen", w.table.reopen),
        (mining_store, "queued_past", w.table.queued_past),
        (dm.mining_spend, "today", spend_today),
        (dm.mining_spend, "add", spend_add),
        (dm.document_facets, "items_facets", items_facets),
        (dm.metrics_gauges, "set_pass_count", pass_count),
        (dm, "utc_now", lambda: datetime.now(UTC) + w.shift),
        (source_ops, "sources_lease", sources_lease),
        (source_ops, "current_native_source", current),
        (slack_sources, "follow_states", follow),
        (customer, "switched_off_orgs", switched_off),
        (decision_extract, "no_model_error", lambda: w.no_model),
        (decision_extract, "extract_document", extract),
        (budget, "namespace_over_cap", over),
        (events, "get_emitter", lambda: _Emitter()),
        (cost_event, "emit_worker_cost_event_for", cost),
        (speaker_saga, "after_mined", after_mined),
        (metrics, "set_mining_held", lambda **kw: w.gauge.append((kw["notice"], kw["no_entry"]))),
    ]:
        monkeypatch.setattr(target, name, fn)
    return w


def _known(world: _World) -> None:
    """The world's sources already discovered and backfilled by an earlier pass."""
    world.run()
    world.mined.clear()
    world.scans.clear()
    world.pages.clear()


# --- Gates ---


def test_nothing_runs_before_every_process_runs_the_migration(world: _World) -> None:
    world.fleet = False
    world.write("u1")
    result = world.run()
    assert (result.orgs, world.scans, world.pages, world.mined) == (0, [], [], [])


@pytest.mark.parametrize(
    "src",
    [
        _drive(mine_decisions=False),
        _drive(kind_options={}),  # rolling
        _drive(active=False),
        dataclasses.replace(_drive(), access=MIRRORED_ACCESS),
    ],
    ids=["off", "rolling", "inactive", "mirrored"],
)
def test_a_source_that_does_not_mine_is_neither_scanned_nor_mined(
    world: _World, src: KnowledgeSource
) -> None:
    world.sources = [src]
    world.write("u1", src=_drive())
    world.run()
    assert (world.scans, world.mined, world.table.rows) == ([], [], {})


def test_an_assigned_source_mines_only_with_its_controls_switch(world: _World) -> None:
    src = _assigned()
    assert src.access == NAMESPACE_ACCESS
    world.sources = [src]
    world.write("w1", src=src)
    world.run()
    assert world.mined == []
    world.controls_of(src, '{"mine_decisions": true}')
    world.run()
    assert world.uris_mined() == ["w1"]


# --- Discovery and backfill ---


def test_a_new_source_mines_only_once_its_backlog_is_known_newest_said_first(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a source starts mining before its backfill read its last page, or mines
    its backlog in another order than newest said first."""
    monkeypatch.setattr(dm, "BACKFILL_PAGE", 2)
    monkeypatch.setattr(dm, "BACKFILL_PAGES", 1)
    monkeypatch.setattr(dm, "BATCH", 2)
    for i in range(5):
        world.write(f"u{i}", said=NOW - timedelta(days=10 - i))
    world.run()
    world.run()
    # Two pages of two read, and the recent writes the scan read: pending, none mined.
    assert world.mined == [] and len(world.table.rows) == 5
    assert world.pages == [("source:decks", ""), ("source:decks", "u1")]
    world.run()  # the last page: the backlog is known, and the newest go first
    assert world.uris_mined() == ["u4", "u3"]
    world.run()
    assert world.uris_mined() == ["u4", "u3", "u2", "u1"]


def test_the_scan_reads_at_most_its_pages_and_a_page_only_after_a_full_one(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(dm, "DISCOVERY_PAGE", 2)
    monkeypatch.setattr(dm, "DISCOVERY_PAGES", 3)
    world.sources.append(_drive("notes", NOTES))
    _known(world)
    for i in range(7):
        world.write(f"n{i}")
    world.run()
    # Three full pages, bound to the mining homes; the cursor resumes after the sixth.
    assert [s["limit"] for s in world.scans] == [2, 2, 2]
    assert {tuple(s["namespaces"]) for s in world.scans} == {(NS,)}
    assert world.scans[1]["version"] == world.docs[(NS, "n1")]["version"]
    assert world.cursor[f"discovery/{ORG}"]["version"] == world.docs[(NS, "n5")]["version"]
    world.scans.clear()
    world.run()  # one short page: the scan ends
    assert len(world.scans) == 1
    assert sorted(uri for (_o, _s, _n, uri) in world.table.rows) == [f"n{i}" for i in range(7)]


def test_a_document_no_mining_source_wrote_is_left_out(world: _World) -> None:
    _known(world)
    world.write("person", actor="human:ana@acme.com")
    world.write("other", src=_drive("other", "00000000-0000-4000-8000-0000000000ff"))
    world.run()
    assert world.table.rows == {} and world.mined == []


def test_a_removed_document_s_row_is_deleted_when_the_scan_reads_its_tombstone(
    world: _World,
) -> None:
    _known(world)
    world.write("u1")
    world.run()
    assert world.table.of("u1").state == "mined"
    world.remove("u1")
    result = world.run()
    assert result.forgotten == 1 and world.table.rows == {}


def test_a_rewrite_at_the_mined_revision_mines_nothing_again(world: _World) -> None:
    """A metadata-only rewrite writes a new version at the same revision: its row stays
    mined. A new revision is mined again."""
    _known(world)
    world.write("u1")
    world.run()
    world.write("u1")  # same revision, new version
    world.run()
    assert world.uris_mined() == ["u1"] and world.table.of("u1").state == "mined"
    world.write("u1", revision="r2")
    world.run()
    assert world.uris_mined() == ["u1", "u1"]
    assert world.table.of("u1").mined_revision == "r2"


def test_a_native_source_s_mined_map_is_taken_once_and_its_keys_cleared(
    world: _World,
) -> None:
    """Fails when a document the sync's own leg mined is mined again, or the map and the
    failed tries beside it stay in the sync state."""
    world.write("u1")
    world.write("u2", revision="r2")
    detail = {"status": "ok", "mined": {"u1": "r1", "u2": "r1"}, "extract_waits": {"u2": 1}}
    world.states["decks"] = {"state_value": "v", "detail": json.dumps(detail)}
    world.run()
    # u1 at its mined revision; u2 changed since its sync mined it.
    assert world.uris_mined() == ["u2"]
    assert world.table.of("u1").state == "mined"
    after = json.loads(world.states["decks"]["detail"])
    assert after == {"status": "ok"} and world.states["decks"]["state_value"] == "v"


# --- Mining ---


def test_a_document_is_mined_as_the_source_s_work(world: _World) -> None:
    _known(world)
    world.write("u1")
    result = world.run()
    [(uri, actor, attribution)] = world.mined
    assert (uri, actor) == ("u1", SYNC_WORKER_ACTOR)
    assert (attribution.org, attribution.namespace) == (ORG, NS)
    assert [(r["namespace"], r["operation"]) for r in world.cost_rows] == [
        (NS, "worker.decision_mining")
    ]
    row = world.table.of("u1")
    assert (row.state, row.mined_revision, row.tries) == ("mined", "r1", 0)
    assert row.mined_at is not None and row.spent_usd >= 0
    assert (result.mined, result.failed) == (1, 0)


# --- Rolling sources ---

TURN_LEASE = turn_lease_name(ORG, NS, "decks")


def _rolling(world: _World) -> None:
    """The world's source as a rolling one (28 days) an admin turned mining on for, whose
    clock started 30 days ago."""
    world.sources = [_drive(kind_options={"rolling_days": 28}, mining_enabled_at=NOW.isoformat())]
    since = (NOW - timedelta(days=30)).replace(microsecond=0).isoformat()
    world.states["decks"] = {"state_value": "v", "detail": json.dumps({"rolling_since": since})}


def _mined_ranges(world: _World) -> dict[str, Any]:
    return dict(json.loads(world.states["decks"]["detail"]).get("rolling_mined") or {})


def _due_in(world: _World, seconds: float) -> str:
    """The derivation time of a copy of the world's rolling source whose decisions come
    due `seconds` from now."""
    window = dm.rolling.rolling_of(world.sources[0])
    assert window is not None
    lead = window.expire_age - dm.rolling.DECISION_LEAD
    return (datetime.now(UTC) + timedelta(seconds=seconds) - lead).isoformat()


def test_a_rolling_source_s_copies_are_recorded_in_one_write_under_the_turn_lease_first(
    world: _World,
) -> None:
    """Fails when a rolling source's copies are mined before their revisions and
    derivation times are in the sync state's mined ranges (which the sweep stamps their
    decisions by), recorded without the turn lease or in a write per copy, mined while the
    turn lease is still held, which would keep the source's sync turns and sweep waiting,
    or with the extractor's rolling refusal on."""
    _rolling(world)
    _known(world)
    derived = (NOW - timedelta(days=1)).replace(microsecond=0)
    for uri in ("u1", "u2"):
        world.write(uri, derived_at=derived.isoformat())
    seen: list[tuple[bool, bool]] = []

    def answer(uri: str) -> ExtractReport:
        seen.append((uri in _mined_ranges(world), TURN_LEASE in world.holding))
        return ExtractReport(uri, False)

    world.answer = answer
    world.leased.clear()
    world.run()
    assert sorted(world.uris_mined()) == ["u1", "u2"] and world.rolling_ok == [True, True]
    assert seen == [(True, False), (True, False)]
    assert TURN_LEASE in world.leased and world.state_writes == ["decks"]
    assert world.sources_leases == 1
    revisions = {uri: world.docs[(NS, uri)]["revision"] for uri in ("u1", "u2")}
    assert _mined_ranges(world) == {
        uri: [[rev, rev, derived.isoformat()]] for uri, rev in revisions.items()
    }
    assert json.loads(world.states["decks"]["detail"])["rolling_since"]
    assert {world.table.of(uri).state for uri in ("u1", "u2")} == {"mined"}


def test_a_rolling_copy_whose_decisions_would_come_due_at_once_waits_to_be_derived_again(
    world: _World,
) -> None:
    """Fails when a copy whose decisions the sweep would stamp at once is mined (one
    derived 26 days ago, and one with no derivation time, counted from the clock's start),
    is settled for good, so that its copy derived again at the same revision is never
    mined, records a range, takes the namespace's sources lease with no range to add, or
    is left for the cap, which it pays a read for, rather than for its window."""
    _rolling(world)
    _known(world)
    world.write("old", derived_at=(NOW - timedelta(days=26)).isoformat())
    world.write("legacy")
    # Settled before the cap is read: never left for the cap, nor queued for a budget.
    world.over_cap = {(ORG, NS)}
    result = world.run()
    assert world.mined == [] and result.waiting == 2 and _mined_ranges(world) == {}
    assert world.sources_leases == 0 and world.state_writes == []
    for uri in ("old", "legacy"):
        row = world.table.of(uri)
        assert (row.state, row.reason, row.tries) == ("waiting", mining.ROLLING_WINDOW, 0)
    # Derived again at the same revision: mined once its wait is over.
    world.over_cap = set()
    world.write("old", derived_at=NOW.isoformat())
    row = world.table.of("old")
    world.table.rows[(ORG, DECKS, NS, "old")] = dataclasses.replace(row, ripe_at=NOW)
    world.run()
    assert world.uris_mined() == ["old"] and list(_mined_ranges(world)) == ["old"]


def test_a_rolling_copy_whose_decisions_come_due_before_the_pass_s_writes_end_waits(
    world: _World,
) -> None:
    """Fails when a copy whose range would come due while the pass may still write its
    decisions, after the turn lease is let go, is mined or recorded: a sweep in between
    would read every edge before they are written and drop the range, and the decisions
    would outlive the window. A copy due once the pass's writes have ended (its deadline,
    the write margin past it and the slack a slowed write is given) is mined."""
    _rolling(world)
    _known(world)
    ends = 600.0 + dm._MINE_MARGIN_S + dm._LATE_WRITE_S
    world.write("soon", derived_at=_due_in(world, ends - 120))
    world.write("later", derived_at=_due_in(world, ends + 120))
    result = world.run(deadline_s=600.0)
    assert world.uris_mined() == ["later"] and result.waiting == 1
    row = world.table.of("soon")
    assert (row.state, row.reason, row.tries) == ("waiting", mining.ROLLING_WINDOW, 0)
    assert list(_mined_ranges(world)) == ["later"]


def test_a_rolling_copy_is_judged_by_the_window_its_source_holds_now(world: _World) -> None:
    """Fails when the copies are judged by the registration the pass read at its start: a
    window shortened since would let a copy whose decisions are due under it be mined,
    and a source attested since would still record ranges."""
    _rolling(world)
    _known(world)
    world.write("u1", derived_at=(NOW - timedelta(days=10)).isoformat())
    world.fresh[DECKS] = dataclasses.replace(world.sources[0], kind_options={"rolling_days": 7})
    result = world.run()
    assert world.mined == [] and result.waiting == 1 and _mined_ranges(world) == {}
    assert world.table.of("u1").reason == mining.ROLLING_WINDOW
    # Attested since: not rolling, so the copy is mined with no range.
    world.fresh[DECKS] = dataclasses.replace(world.sources[0], kind_options=ATTESTED)
    row = world.table.of("u1")
    world.table.rows[(ORG, DECKS, NS, "u1")] = dataclasses.replace(row, ripe_at=NOW)
    world.run()
    assert world.uris_mined() == ["u1"] and _mined_ranges(world) == {}
    assert world.sources_leases == 0 and world.state_writes == []


@pytest.mark.parametrize("why", ["turn_lease_busy", "sources_lease_busy", "source_gone"])
def test_a_rolling_source_that_cannot_record_its_ranges_is_left_to_a_later_pass(
    world: _World, why: str
) -> None:
    """Fails when a rolling source's rows are mined, settled or its sync state written
    while its turn lease or its namespace's sources lease is busy, or once the source is
    gone: the rows stay pending for a later pass."""
    _rolling(world)
    _known(world)
    world.write("u1", derived_at=NOW.isoformat())
    if why == "turn_lease_busy":
        world.busy.add(TURN_LEASE)
    elif why == "sources_lease_busy":
        world.sources_busy = True
    else:
        world.fresh[DECKS] = None
    world.run()
    assert world.mined == [] and world.table.of("u1").state == "pending"
    assert world.state_writes == [] and _mined_ranges(world) == {}
    world.busy.clear()
    world.sources_busy = False
    world.fresh.clear()
    world.run()
    assert world.uris_mined() == ["u1"]


def test_a_rolling_copy_purged_after_the_pass_chose_it_is_forgotten_with_no_try(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a copy the sweep purged between the pass's choice and the read under the
    turn lease is mined from the head the pass read first, which counts a try for a
    document that is gone, rather than forgotten."""
    _rolling(world)
    _known(world)
    world.write("u1", derived_at=NOW.isoformat())
    heads = dm.documents.mining_heads

    async def purged_once_chosen(org: str, ns: str, uris: Any, *, searchable: bool = False) -> Any:
        found = await heads(org, ns, uris, searchable=searchable)
        if searchable:
            world.docs.pop((NS, "u1"), None)
        return found

    monkeypatch.setattr(dm.documents, "mining_heads", purged_once_chosen)
    result = world.run()
    assert world.mined == [] and (result.forgotten, result.failed) == (1, 0)
    assert (ORG, DECKS, NS, "u1") not in world.table.rows


def test_a_source_that_is_not_rolling_records_no_range(world: _World) -> None:
    """Fails when a source with a terms attestation, not rolling, takes the sources lease,
    records a range, or has its copy stamped while the source was rolling refused by the
    extractor, which judges by the copy: the worker alone records ranges, and judges by
    the source as it reads under the turn lease whether one is needed."""
    _known(world)
    world.write("u1", derived_at=NOW.isoformat(), source_terms="rolling")
    world.leased.clear()
    world.run()
    assert world.uris_mined() == ["u1"] and world.rolling_ok == [True]
    assert TURN_LEASE in world.leased and world.sources_leases == 0
    assert "decks" not in world.states


def test_a_source_whose_attestation_is_withdrawn_during_the_pass_records_ranges_first(
    world: _World,
) -> None:
    """Fails when the copies of a source attested as the pass read it, whose attestation is
    withdrawn with mining turned on in the same update, are mined with no range: before
    the source's turn, by the registration the pass read, or during its mining, by the
    one its copies were judged by. The sweep would not stamp their decisions."""
    _known(world)
    for uri in ("u1", "u2"):
        world.write(uri, derived_at=NOW.replace(microsecond=0).isoformat())
    withdrawn = _drive(kind_options={}, mining_enabled_at=NOW.isoformat())

    def answer(uri: str) -> ExtractReport:
        world.fresh[DECKS] = withdrawn
        return ExtractReport(uri, False)

    world.answer = answer
    world.run()
    [first] = world.uris_mined()
    [other] = {"u1", "u2"} - {first}
    assert world.table.of(other).state == "pending" and world.state_writes == []
    world.run()
    assert world.uris_mined() == [first, other] and list(_mined_ranges(world)) == [other]


def test_an_overloaded_read_under_the_turn_lease_is_counted_as_the_source_s_failure(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a busy server answering a read under the turn lease leaves a rolling
    source's rows unmined with no error or tally, as a busy sources lease does."""
    from server.knowledge.app import sources as source_ops

    _rolling(world)
    _known(world)
    world.write("u1", derived_at=NOW.isoformat())

    async def busy(src: KnowledgeSource) -> KnowledgeSource | None:
        raise OverloadedError("every pooled connection was busy")

    monkeypatch.setattr(source_ops, "current_native_source", busy)
    result = world.run()
    assert world.mined == [] and world.table.of("u1").state == "pending"
    assert result.errors == [f"{NS}/decks: mining OverloadedError"]


def test_a_document_not_searchable_yet_waits_with_no_try_and_backs_off(world: _World) -> None:
    """Fails when a document whose chunks are not live is given up, counts a try, or is
    chosen again before its wait doubles."""
    _known(world)
    world.write("u1", searchable=False)
    waits = []
    for _ in range(3):
        world.run()
        row = world.table.of("u1")
        assert (row.state, row.reason, row.tries) == ("waiting", "not_searchable", 0)
        waits.append(round((row.ripe_at - datetime.now(UTC)).total_seconds() / 60))
        # Chosen again once the wait is over.
        world.table.rows[(ORG, DECKS, NS, "u1")] = dataclasses.replace(row, ripe_at=NOW)
    assert waits == [1, 2, 4] and world.mined == []
    world.docs[(NS, "u1")]["live"] = True
    world.run()
    assert world.uris_mined() == ["u1"]


def test_a_machine_authored_document_is_never_mined(world: _World) -> None:
    _known(world)
    world.write("bot", author_kind="bot")
    world.write("summary", ingested_format="meeting_summary")
    result = world.run()
    assert world.mined == [] and result.skipped == 2
    assert {world.table.of(u).reason for u in ("bot", "summary")} == {"machine_authored"}


def test_a_thread_waits_its_source_s_quiet_period(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a thread still going is mined, or a source's own quiet period does not
    change when it is."""
    monkeypatch.setattr(settings, "knowledge_mining_quiet_period_seconds", 6 * 3600)
    _known(world)
    world.write("thread", item_type="issue_thread", said=NOW - timedelta(hours=2))
    world.write("doc", said=NOW - timedelta(hours=2))
    world.run()
    assert world.uris_mined() == ["doc"]
    assert world.table.of("thread").ripe_at == NOW + timedelta(hours=4)
    # Its last turn, not its revision time, says when it was last said.
    rev = world.docs[(NS, "thread")]["revision"]
    world.write("thread", item_type="issue_thread", revision="r2")
    world.said[(NS, "thread", rev + 1)] = NOW - timedelta(hours=7)
    world.run()
    assert world.uris_mined() == ["doc", "thread"]


def test_a_source_s_own_quiet_period_is_read_from_its_controls(world: _World) -> None:
    src = _assigned()
    world.sources = [src]
    world.controls_of(src, '{"mine_decisions": true, "quiet_period_s": 60}')
    world.write("t1", src=src, item_type="issue_thread", said=NOW - timedelta(minutes=5))
    world.run()
    assert world.uris_mined() == ["t1"]


@pytest.mark.parametrize("why", ["switched_off", "switch_unread", "no_model", "over_cap"])
def test_a_deferred_org_s_rows_wait_with_why_and_no_try(world: _World, why: str) -> None:
    from server.llm import customer

    _known(world)
    world.write("u1")
    if why == "switched_off":
        world.off = frozenset({ORG})
    elif why == "switch_unread":
        world.off = customer.SwitchUnread("old")
    elif why == "no_model":
        world.no_model = "no key"
    else:
        world.over_cap = {(ORG, NS)}
    world.run()
    row = world.table.of("u1")
    assert world.mined == [] and (row.state, row.reason, row.tries) == ("waiting", why, 0)
    # A pass that finds it waiting for the same reason writes nothing.
    version = row.version
    world.run()
    assert world.table.of("u1").version == version


def test_a_failed_try_counts_and_is_given_up_after_its_passes(world: _World) -> None:
    _known(world)
    world.write("u1")
    world.answer = lambda uri: ExtractReport(uri, False, error="model down")
    for n in range(1, failures.GIVE_UP_PASSES + 1):
        result = world.run()
        row = world.table.of("u1")
        assert (row.tries, row.reason, result.failed) == (n, "not_run", 1)
    assert row.state == "failed" and result.given_up == 1
    world.run()
    assert len(world.mined) == failures.GIVE_UP_PASSES
    # Written again, it is tried anew.
    world.answer = None
    world.write("u1", revision="r2")
    world.run()
    assert world.table.of("u1").state == "mined"


@pytest.mark.parametrize(("docs", "noted"), [(1, False), (3, True)])
def test_a_model_outage_is_the_worker_s_failure_from_two_tries(
    world: _World, docs: int, noted: bool
) -> None:
    """One document tried tells nothing of the model; most of the org's tries failing is
    the worker's failure."""
    _known(world)
    for i in range(docs):
        world.write(f"u{i}")
    world.answer = lambda uri: ExtractReport(uri, False, error="model down")
    ctx = pass_context.begin(dm.WORKER)
    try:
        world.run()
    finally:
        pass_context.clear()
    assert bool(ctx.failures) is noted


def test_a_hold_on_the_namespace_leaves_its_rows_waiting_with_no_try(world: _World) -> None:
    _known(world)
    world.write("u1", said=NOW - timedelta(hours=1))
    world.write("u2", said=NOW - timedelta(hours=2))
    world.answer = lambda uri: ExtractReport(
        uri, False, held=ModelCallRefused("busy", hold_s=600.0)
    )
    world.run()
    assert world.uris_mined() == ["u1"]
    assert {(r.state, r.reason, r.tries) for r in world.table.rows.values()} == {
        ("waiting", "held", 0)
    }
    world.run()  # held until the hold ends: nothing tried
    assert world.uris_mined() == ["u1"]


def test_at_most_its_concurrency_of_an_org_s_sources_mine_at_once(world: _World) -> None:
    world.sources = [
        _drive(f"s{i}", f"00000000-0000-4000-8000-00000000010{i}")
        for i in range(dm.MINING_CONCURRENCY + 2)
    ]
    _known(world)
    for src in world.sources:
        world.write(f"{src.name}-doc", src=src)

    async def run() -> None:
        world.gate = asyncio.Event()
        task = asyncio.create_task(dm.run_pass(deadline_s=600.0))
        for _ in range(2_000):  # every source that may start has started
            await asyncio.sleep(0)
        world.gate.set()
        await task

    asyncio.run(run())
    assert world.most == dm.MINING_CONCURRENCY and len(world.mined) == len(world.sources)


def test_no_document_is_started_with_too_little_of_the_pass_left(world: _World) -> None:
    _known(world)
    world.write("u1")
    world.run(deadline_s=80.0)  # 50 s of read time: less than a document is started with
    assert world.mined == [] and world.table.of("u1").state == "pending"
    world.run(deadline_s=100.0)
    assert world.uris_mined() == ["u1"]


def test_a_document_out_of_a_whole_pass_s_read_time_is_given_up_at_once(world: _World) -> None:
    _known(world)
    world.write("u1")
    world.answer = lambda uri: ExtractReport(uri, False, out_of_time=True)
    result = world.run()
    row = world.table.of("u1")
    assert (row.state, row.reason, result.given_up) == ("failed", "too_large_for_pass", 1)


def test_a_switch_turned_off_mid_pass_mines_no_later_document(world: _World) -> None:
    _known(world)
    world.write("u1", said=NOW - timedelta(hours=1))
    world.write("u2", said=NOW - timedelta(hours=2))

    def flip(uri: str) -> None:
        world.sources = [dataclasses.replace(world.sources[0], mine_decisions=False)]

    world.answer = flip
    world.run()
    assert world.uris_mined() == ["u1"] and world.table.of("u2").state == "pending"


def test_a_source_another_process_mines_is_left_to_it(world: _World) -> None:
    _known(world)
    world.write("u1")
    world.busy.add(dm.lease_name(ORG, DECKS))
    world.run()
    assert world.mined == [] and world.table.of("u1").state == "pending"


def test_a_revision_written_while_its_document_is_mined_stays_pending(world: _World) -> None:
    """Fails when the outcome of a run overwrites the row the scan made pending at a newer
    revision: the newer text would never be mined."""
    _known(world)
    world.write("u1")

    def rewritten(uri: str) -> None:
        # The scan, meanwhile, made the row pending at the document's next revision.
        row = world.table.of("u1")
        newer = dataclasses.replace(row, revision="r2", version=row.version + 1)
        world.table.rows[(ORG, DECKS, NS, "u1")] = newer

    world.answer = rewritten
    world.run()
    row = world.table.of("u1")
    assert (row.state, row.revision, row.mined_revision) == ("pending", "r2", "r1")


def test_a_row_whose_document_went_while_it_was_mined_is_not_brought_back(
    world: _World,
) -> None:
    _known(world)
    world.write("u1")

    def removed(uri: str) -> None:
        del world.table.rows[(ORG, DECKS, NS, "u1")]

    world.answer = removed
    world.run()
    assert world.table.rows == {}


def test_a_chat_document_waits_for_its_channel_s_notice(world: _World) -> None:
    """Fails when a document of a channel whose members were not told that a model reads
    it is mined, or the gauge counts something other than the documents waiting now."""
    world.sources = [_chat()]
    told = {"read_from": "2026-12-01T00:00:00+00:00", "status": "ok", "mining_notice": "named"}
    world.follow[CHAT] = {
        "slack_channels": {"C1": told, "C2": {**told, "mining_notice": "pending"}}
    }
    _known(world)
    said = NOW - timedelta(days=1)
    for channel in ("C1", "C2", "C3"):
        world.write(
            f"slack://T0ACME01/{channel}/1765700000.000100", item_type="slack_thread", said=said
        )
    world.run()
    assert world.uris_mined() == ["slack://T0ACME01/C1/1765700000.000100"]
    reasons = sorted(r.reason for r in world.table.rows.values() if r.state == "waiting")
    assert reasons == ["no_entry", "pending_notice"]
    assert world.gauge[-1] == (1, 1)
