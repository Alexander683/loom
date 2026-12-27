"""The `decision_mining` worker's pass (docs/features/knowledge.md#mining-decisions): it
finds the documents of every source that mines (`mining.mines`), records each one's mining
state in `loom.decision_mining`, and mines the ripe ones into decision rows in the
source's namespace (`decision_extract.extract_document`, as `loom decisions extract`
does), each source's newest said first.

Discovery. One scan of an org's mining homes a pass (`documents.written_since` bound to
their namespaces, behind one org cursor) finds the documents written since the last one; a
document of a mining source whose revision is not the one last mined becomes `pending`,
ripe at once or, for a thread, the source's quiet period after its last message. A
source that starts mining is first backfilled: its stored documents are paged into
`pending` rows over as many passes as they take, and it is mined only once its whole
backlog is known, so its newest documents go first. A native source's first backfill
takes the revisions its sync state records as mined, so nothing is mined again. A
removed document's row is deleted when the scan reads its tombstone.

Mining. Each source's ripe rows are mined one at a time under the source's own lease,
up to `MINING_CONCURRENCY` sources of an org at once, while the pass has read time left.
A document whose chunks are not searchable yet waits and is chosen again later; a
machine-authored one is skipped; a chat document whose channel's members were not told
that a model reads it waits for the notice. The org's switch, a hold on the namespace's
model calls and the namespace's share of its daily cost cap
(`knowledge_source_sync_cap_share`) leave the rows waiting. A failed try is counted on
the revision and given up after `failures.GIVE_UP_PASSES`; a document that ran out of a
whole pass's read time is given up at once. Nothing runs before every live process runs
`DECISION_MINING_MIGRATION`.

Options and budget. A source's mining options skip what they leave out
(`mining.not_mined_for`: a container not selected, a facet value excluded). Each source
mines within its daily budget (`mining_budget`): the day's spend is read once a pass and
every document's spend, its lineage calls apart, is recorded before the next document's
check. Once the budget is spent, or set to 0, every ripe pending row of the source is
queued, and the next UTC day's passes choose the queued rows with the pending ones, newest
said first: nothing is dropped. The cap and the org's holds are checked first, and leave
the rows waiting as before. Each pass publishes how many sources have a document queued
for a spent budget longer than `knowledge_mining_queue_alert_days`.

Rolling sources. A source of a rolling kind has its chosen copies judged by its
registration as it reads under the turn lease its sync turns and the governance pass's
sweep hold, not as the pass read it. Before a rolling source's copies (`rolling.rolling_of`)
are mined, their revisions and derivation times are recorded in the source's sync state
(`rolling.MINED_KEY`) in one write under that lease, so no sweep rewrites the mined ranges
from an older read. The sweep stamps the decisions citing a recorded revision when it
comes due (`rolling.decision_due`), confirmed or not, before the copy's window ends. The
lease is let go before the mining, so a copy whose decisions could come due before the
pass's writes end, with an hour's slack for a slowed write, waits (`window`) until a turn
derives it again or the sweep removes it: no sweep drops a range before it reads every
edge mined from it. A registration whose window changed since, an attestation withdrawn
included, mines no later document of the pass.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import itertools
import logging
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

from server.code.app.anchor_reads import Cursor
from server.core import instances, leases, org_registry, source_context
from server.core.ch import sequential_reads
from server.core.datetimes import as_aware_utc, parse_iso_aware, utc_now
from server.core.errors import LLMDisabledError, OverloadedError
from server.knowledge.app.anchor_pass import DIRTY_GRACE_S
from server.knowledge.app.mining_budget import TurnBudget, open_budgets
from server.knowledge.app.source_sync import SourceTally, as_source, source_turn
from server.knowledge.domain import failures, mining, rolling
from server.knowledge.domain import slack as slack_domain
from server.knowledge.domain import source_controls as controls_domain
from server.knowledge.domain.sources import (
    CHAT_KIND,
    SYNC_WORKER_ACTOR,
    KnowledgeSource,
    copy_tag,
    is_assigned,
    is_worker_source,
    json_object,
    served,
)
from server.knowledge.store import decision_mining as store
from server.knowledge.store import discussion_turns, document_facets, documents, mining_spend
from server.knowledge.store import source_controls as controls_store
from server.knowledge.store import sources as source_store
from server.knowledge.store.decision_mining import MiningRow
from server.llm import customer
from server.observability import cost_accumulator, metrics, metrics_gauges
from server.settings import settings
from server.workers import pass_context
from server.workers.holds import Held, hold_seconds

if TYPE_CHECKING:
    from server.knowledge.store.documents import MiningHead
    from server.memory.app.decision_extract import ExtractReport

log = logging.getLogger(__name__)

WORKER = "decision_mining"
# The state namespace of the worker's cursors (`Cursor`).
CURSOR_NS = "decision_mining"
DISCOVERY_PAGE = 2_000  # not a setting: candidate keys one page of the scan reads
DISCOVERY_PAGES = 5  # not a setting: pages one org's scan reads a pass
BACKFILL_PAGE = 5_000  # not a setting: addresses one page of a backfill reads
BACKFILL_PAGES = 4  # not a setting: pages one source's backfill reads a pass
BATCH = 20  # not a setting: the ripe rows of one source a pass chooses
MINING_CONCURRENCY = 4  # not a setting: an org's sources mined at once
# A source's mining lease, renewed while held: the takeover wait once a holder dies.
MINING_LEASE_TTL_S = 120.0  # not a setting
# How long before the pass's deadline a document's model reads stop, so its writes and
# their audit rows finish inside the pass.
_MINE_MARGIN_S = 30.0  # not a setting: time for the writes after the last read
# How long past that margin a write unit the deadline's cancel left running may still land
# before the range a rolling copy mined in the pass is recorded under may come due: an
# insert slowed by retries or a busy server lands before the sweep reads its edges.
_LATE_WRITE_S = 3600.0  # not a setting: slack for a slowed write, not a measured bound
# A document is not started with less read time than this left: the try would be spent
# on a run cut short.
_MIN_MINE_S = 60.0  # not a setting: a small document's read and support check
# A document whose reads run out with at least this share of a pass's read time will not
# finish in any pass.
_FULL_READ_SHARE = 0.75  # not a setting: a bound on how much of a pass one document may need
# not a setting: one document tried tells nothing of the model, so a pass is judged from
# two (or from a source that failed whole)
_LEAST_TRIES = 2
# The values of one facet a document's exclusion check reads: past any field's values.
_FACET_VALUES_READ = 1_000  # not a setting: a bound on one keyed read per document
# Namespaces whose model calls are held, each until its hold ends: their rows wait.
_HELD: Held[tuple[str, str]] = Held()
_turns = itertools.count()  # each pass starts one org further on


@dataclass(frozen=True)
class Mining:
    """A source that mines, with its quiet period and its mining options."""

    src: KnowledgeSource
    quiet_s: int
    mining_json: str = ""
    options: controls_domain.MiningOptions = field(default_factory=controls_domain.MiningOptions)

    @property
    def sid(self) -> str:
        return self.src.source_id

    @property
    def budget_usd(self) -> float:
        """What the source may spend mining in a UTC day, as the settings read now."""
        return self.options.budget_usd(float(settings.knowledge_source_mining_daily_budget_usd))


@dataclass
class MiningPassResult:
    """What one pass did, as `loom.worker_status` reads it (`workers.decision_mining`)."""

    orgs: int = 0
    # Rows the scans and backfills made pending, and rows of removed documents deleted.
    discovered: int = 0
    forgotten: int = 0
    mined: int = 0
    # Decision rows the mined documents tagged source-changed rather than rewriting them.
    flagged: int = 0
    given_up: int = 0
    failed: int = 0  # failed tries, each counted once
    skipped: int = 0  # machine-authored documents
    waiting: int = 0  # rows left to wait: not searchable, a hold, the cap
    queued: int = 0  # chosen rows queued for a spent or paused daily budget
    # Rows the sources' mining options left out: a container not selected, a facet excluded.
    left_out: int = 0
    # The mined orgs' chat documents held back because their channel's members were not
    # told that a model reads it (`notice`), or the source records no entry for it
    # (`no_entry`), as the table holds them after the pass.
    held_notice: int = 0
    held_no_entry: int = 0
    errors: list[str] = field(default_factory=list)
    # What stops every org's mining: a hold on every org's calls, no model, or a stop.
    stop: str = ""
    tally: SourceTally = field(default_factory=SourceTally)


@dataclass(frozen=True)
class PassClock:
    """A pass's time: its deadline on `time.monotonic()` and its length."""

    end: float
    deadline_s: float

    @classmethod
    def starting(cls, deadline_s: float) -> PassClock:
        return cls(time.monotonic() + deadline_s, deadline_s)

    @property
    def read_deadline(self) -> float:
        """When a document's model reads stop: shortly before the pass's deadline."""
        return self.end - _MINE_MARGIN_S

    @property
    def full_read_s(self) -> float:
        """The read time a document started early in a pass has: one that runs out of it
        will not fit in any pass."""
        return (self.deadline_s - _MINE_MARGIN_S) * _FULL_READ_SHARE

    def writes_end(self) -> datetime:
        """When the pass's writes are taken to have ended, on the wall clock: its deadline,
        the time a document's writes are given after its last read (`_MINE_MARGIN_S`), and
        the slack a write unit the deadline's cancel left running has past that
        (`_LATE_WRITE_S`)."""
        left = self.end - time.monotonic() + _MINE_MARGIN_S + _LATE_WRITE_S
        return utc_now() + timedelta(seconds=left)

    def time_for_one(self) -> bool:
        return (
            not pass_context.stop_requested()
            and self.read_deadline - time.monotonic() >= _MIN_MINE_S
        )


def lease_name(org: str, source_id: str) -> str:
    return f"decision_mining:{org}:{source_id}"


def _discovery_lease(org: str) -> str:
    return f"decision_mining:discovery:{org}"


def _cursor(org: str) -> Cursor[dict[str, Any]]:
    """An org's discovery state: `version` (the scan's resume point), `mining` (the
    sources that mined at the last pass) and `backfill` (source id -> the last address a
    backfill paged, '' before its first page)."""
    return Cursor(f"discovery/{org}", {}, namespace=CURSOR_NS)


async def backfilling(org: str, source_ids: Iterable[str]) -> set[str]:
    """Those of `source_ids` whose stored documents the scan has not all found: in
    backfill, or not mining at its last pass, which backfills a source that starts. One
    read of the org's discovery state."""
    state = await _cursor(org).read()
    known, backfill = set(state.get("mining") or []), state.get("backfill") or {}
    return {sid for sid in source_ids if sid in backfill or sid not in known}


def _version(row: MiningRow | None) -> int:
    return max(row.version + 1 if row is not None else 0, time.time_ns())


async def run_pass(*, deadline_s: float) -> MiningPassResult:
    """Discover every org's documents, then mine their ripe rows until `deadline_s` is
    near. Nothing runs before every live process runs DECISION_MINING_MIGRATION."""
    result = MiningPassResult()
    if not await instances.fleet_at_cached(mining.DECISION_MINING_MIGRATION):
        pass_context.mark_idle()
        return result
    clock = PassClock.starting(deadline_s)
    refused = await org_registry.work_refused()
    by_org: dict[str, list[KnowledgeSource]] = defaultdict(list)
    for s in await source_store.all_active_sources():
        if mining.eligible(s) and org_registry.takes_work(s.org, refused):
            by_org[s.org].append(s)
    orgs = sorted(by_org)
    start = next(_turns) % len(orgs) if orgs else 0
    work: list[tuple[str, list[Mining]]] = []
    for org in orgs[start:] + orgs[:start]:
        try:
            sources = await mining_sources(org, by_org[org])
            ready = await discover(org, sources, result) if sources else []
        except Exception as e:  # noqa: BLE001 — one org's discovery must not stop the others
            log.warning("%s: discovery in %s failed: %s", WORKER, org, e)
            result.errors.append(f"{org}: discovery {type(e).__name__}")
            continue
        if ready:
            work.append((org, ready))
    result.orgs = len(work)
    await _mine_orgs(work, clock, result)
    await _count_queued_past(work, result)
    result.tally.note("mining", {org for org, _ in work}, unit="documents", least=_LEAST_TRIES)
    if await _count_held(work, result):
        metrics.set_mining_held(notice=result.held_notice, no_entry=result.held_no_entry)
    if not (result.discovered or result.mined or result.failed or result.errors):
        pass_context.mark_idle()
    return result


async def _count_held(work: list[tuple[str, list[Mining]]], result: MiningPassResult) -> bool:
    """Add up the chat documents of `work` that wait for their channel's notice, as the
    table holds them (a held row backs off between checks, so one pass sees only some);
    whether every count was read."""
    read = True
    for org, ready in work:
        chats = [m.sid for m in ready if m.src.kind == CHAT_KIND]
        if not chats:
            continue
        try:
            found = (await store.counts(org, chats)).values()
        except Exception as e:  # noqa: BLE001 — a count read must not fail the mined pass
            log.warning("%s: held counts in %s unread: %s", WORKER, org, e)
            read = False
            continue
        result.held_notice += sum(c.held_notice for c in found)
        result.held_no_entry += sum(c.held_no_entry for c in found)
    return read


async def _count_queued_past(
    work: list[tuple[str, list[Mining]]], result: MiningPassResult
) -> None:
    """Publish how many of the mined sources have a document queued for a spent budget
    since longer than `knowledge_mining_queue_alert_days`, and log each: one read per org.
    A read that fails publishes nothing, so the gauge goes quiet rather than report a
    smaller count."""
    before = utc_now() - timedelta(days=int(settings.knowledge_mining_queue_alert_days))
    waiting: list[str] = []
    try:
        for org, ready in work:
            for sid in await store.queued_past(org, [m.sid for m in ready], before):
                waiting.append(f"{org}/{sid}")
    except Exception as e:  # noqa: BLE001 — the queued count must not fail the mined pass
        log.warning("%s: queued counts unread: %s", WORKER, e)
        result.errors.append(f"queued_past {type(e).__name__}")
        return
    metrics_gauges.set_pass_count(metrics_gauges.DECISION_MINING_QUEUED_PAST, len(waiting))
    if waiting:
        log.warning(
            "%s: %d sources with documents queued for a spent budget past the alert days, "
            "by org/source: %s",
            WORKER,
            len(waiting),
            ", ".join(waiting[:20]),
        )


async def mining_sources(org: str, eligible: Sequence[KnowledgeSource]) -> list[Mining]:
    """The sources of `eligible` that mine, with their quiet periods and options: one
    controls read for all of them. A controls row that does not decode reads as no mining
    option: an assigned source does not mine, a native one mines with the deployment's
    quiet period and budget."""
    rows = await controls_store.read_controls_across(org, [(s.namespace, s.name) for s in eligible])
    found = []
    for s in eligible:
        raw = _mining_json(s, rows.get((s.namespace, s.name)))
        if mining.mines(s, raw):
            options = controls_domain.MiningOptions.parse(raw)
            quiet = options.quiet_period_s
            if quiet is None:
                quiet = settings.knowledge_mining_quiet_period_seconds
            found.append(Mining(s, quiet, raw, options))
    return found


def _mining_json(src: KnowledgeSource, row: dict[str, Any] | None) -> str:
    if row is None:
        return ""
    try:
        decoded = controls_domain.decode_controls(row, kind=src.kind, source_id=src.source_id)
    except controls_domain.ControlsUnreadable:
        return ""
    return decoded.controls.mining_json


# --- Discovery ---


async def discover(org: str, sources: list[Mining], result: MiningPassResult) -> list[Mining]:
    """Make pending the documents of `sources` written since the org's last scan, and page
    each source in backfill further; the sources whose backfill has ended, which may be
    mined. One scan of the sources' homes, never one a source, by one process at a time:
    while another scans the org, the sources its last scan left ready."""
    try:
        async with leases.cluster_lease(_discovery_lease(org), ttl_s=MINING_LEASE_TTL_S):
            return await _discover(org, sources, result)
    except leases.LeaseBusy:
        state = await _cursor(org).read()
        known, backfill = set(state.get("mining") or []), state.get("backfill") or {}
        return [m for m in sources if m.sid in known and m.sid not in backfill]


async def _discover(org: str, sources: list[Mining], result: MiningPassResult) -> list[Mining]:
    cursor = _cursor(org)
    state = await cursor.read()
    clock_ns = time.time_ns()
    now_version = clock_ns - DIRTY_GRACE_S * 10**9
    ids = {m.sid for m in sources}
    known = set(state.get("mining") or [])
    backfill = {sid: str(a) for sid, a in (state.get("backfill") or {}).items() if sid in ids}
    # A source that starts mining is backfilled; one that stopped leaves the cursor.
    for sid in ids - known:
        backfill[sid] = ""
    # With no source mining before, the scan starts at now: the backfill covers the rest.
    version = int(state["version"]) if known and state.get("version") else now_version
    homes = _Homes(sources)
    # A native source's first backfill takes what its sync mined before the scan makes
    # any of its documents pending.
    for m in sources:
        if backfill.get(m.sid) == "" and served(m.src):
            await _import_mined(m)
    for _ in range(DISCOVERY_PAGES):
        found = await documents.written_since(
            org, version, limit=DISCOVERY_PAGE, namespaces=homes.namespaces
        )
        await _pend(org, homes, [(ns, uri) for ns, uri, _ in found], result)
        if len(found) < DISCOVERY_PAGE:
            # Every write older than the clock's grace is read; a later one has a later
            # version.
            version = max(version, now_version)
            break
        version = found[-1][2]
    for m in sources:
        if m.sid in backfill:
            after = await _backfill(m, backfill[m.sid], homes, result)
            if after is None:
                del backfill[m.sid]
            else:
                backfill[m.sid] = after
    await cursor.write({"version": version, "mining": sorted(ids), "backfill": backfill})
    return [m for m in sources if m.sid not in backfill]


class _Homes:
    """Where an org's mining sources' documents live: each source by its namespace and
    the tag that marks a document its own (`copy_tag`)."""

    def __init__(self, sources: Iterable[Mining]) -> None:
        self.by_tag = {(m.src.namespace, copy_tag(m.src)): m for m in sources}
        self.by_namespace: dict[str, list[Mining]] = defaultdict(list)
        for m in self.by_tag.values():
            self.by_namespace[m.src.namespace].append(m)
        self.namespaces = sorted(self.by_namespace)

    def owner(self, namespace: str, head: MiningHead) -> Mining | None:
        """The mining source a live document of `namespace` is the sync's copy of; None
        for any other document."""
        if head["actor"] != SYNC_WORKER_ACTOR:
            return None
        return next(
            (m for t in head["tags"] if (m := self.by_tag.get((namespace, t))) is not None), None
        )


async def _backfill(m: Mining, after: str, homes: _Homes, result: MiningPassResult) -> str | None:
    """Page `m`'s stored documents into pending rows past `after`, up to BACKFILL_PAGES
    pages; the last address paged, or None once the source has no more."""
    src = m.src
    for _ in range(BACKFILL_PAGES):
        uris = await source_store.page_addresses(
            src.org, src.namespace, copy_tag(src), after, BACKFILL_PAGE
        )
        await _pend(src.org, homes, [(src.namespace, u) for u in uris], result)
        if len(uris) < BACKFILL_PAGE:
            return None
        after = uris[-1]
    return after


async def _import_mined(m: Mining) -> None:
    """Record as mined each revision a native source's sync state records as mined
    (`mined`, address -> revision), for each document with no row yet, then clear that
    map and the failed tries beside it under the namespace's sources lease, which a
    rolling source's mined ranges also take (`_rolling_ready`)."""
    from server.knowledge.app import sources as source_ops  # it imports the sync

    src = m.src
    with sequential_reads():
        states = await source_store.read_states(
            src.org, src.namespace, {src.name: src.source_id}, maps=True
        )
    detail = json_object((states.get(src.name) or {}).get("detail", ""))
    stored = detail.get("mined")
    found = {u: r for u, r in (stored if isinstance(stored, dict) else {}).items() if r}
    if found:
        keys = [(src.source_id, src.namespace, u) for u in found]
        rows = await store.rows_of(src.org, keys)
        at = datetime.fromtimestamp(0, UTC)  # unknown: a mined row is never chosen
        await store.write(
            src.org,
            [
                MiningRow(
                    src.namespace,
                    src.source_id,
                    src.namespace,
                    u,
                    str(r),
                    "document",
                    at,
                    at,
                    "mined",
                    mined_revision=str(r),
                    version=_version(None),
                )
                for u, r in sorted(found.items())
                if (src.source_id, src.namespace, u) not in rows
            ],
        )
    if "mined" not in detail and "extract_waits" not in detail:
        return
    async with source_ops.sources_lease(src.org, src.namespace):
        with sequential_reads():
            if await source_ops.current_native_source(src) is None:
                return
            states = await source_store.read_states(
                src.org, src.namespace, {src.name: src.source_id}, maps=True
            )
        current = states.get(src.name) or {}
        detail = json_object(current.get("detail", ""))
        detail.pop("mined", None)
        detail.pop("extract_waits", None)
        await source_store.write_state(
            src.org,
            src.namespace,
            src.name,
            source_id=src.source_id,
            state_value=current.get("state_value", ""),
            detail=detail,
        )


async def _pend(
    org: str, homes: _Homes, keys: Sequence[tuple[str, str]], result: MiningPassResult
) -> None:
    """Bring the rows of the documents `keys` (namespace, address) up to their heads: a
    removed document's row is deleted, a live one whose revision is neither the row's nor
    the one last mined becomes pending. A document no mining source wrote is left out."""
    by_ns: dict[str, set[str]] = defaultdict(set)
    for ns, uri in keys:
        if ns in homes.by_namespace:
            by_ns[ns].add(uri)
    for ns, uris in sorted(by_ns.items()):
        heads = await documents.mining_heads(org, ns, sorted(uris))
        live = [(m, h) for h in heads if not h["gone"] and (m := homes.owner(ns, h))]
        gone = [h["source_uri"] for h in heads if h["gone"]]
        # A removed document's row, whichever source of the namespace holds it.
        wanted = [(m.sid, ns, h["source_uri"]) for m, h in live] + [
            (m.sid, ns, uri) for uri in gone for m in homes.by_namespace[ns]
        ]
        rows = await store.rows_of(org, wanted)
        forgotten = sorted({uri for _sid, _ns, uri in rows} & set(gone))
        await store.forget(org, ns, forgotten)
        result.forgotten += len(forgotten)
        said = await discussion_turns.last_said(
            org, [(ns, h["source_uri"], h["revision"]) for _m, h in live]
        )
        writes = [
            row
            for m, h in live
            if (
                row := pending_row(
                    m,
                    ns,
                    h,
                    said.get((ns, h["source_uri"], h["revision"])),
                    rows.get((m.sid, ns, h["source_uri"])),
                )
            )
            is not None
        ]
        await store.write(org, writes)
        result.discovered += len(writes)


def pending_row(
    m: Mining, namespace: str, head: MiningHead, last_said: datetime | None, row: MiningRow | None
) -> MiningRow | None:
    """The pending row of a live document of `m`, or None when its stored row already has
    its revision (a metadata-only rewrite keeps it, so a new version alone never mines
    again) or was last mined at it."""
    revision = mining.mined_revision(head)
    if row is not None and revision in (row.revision, row.mined_revision):
        return None
    meta = dict(head)
    origin = mining.origin_of_doc(meta)
    said = mining.said_at_of(meta, last_said, as_aware_utc(head["ingested_at"]))
    return MiningRow(
        m.src.namespace,
        m.sid,
        namespace,
        head["source_uri"],
        revision,
        origin,
        said,
        mining.ripe_at(said, origin, m.quiet_s),
        "pending",
        mined_revision=row.mined_revision if row is not None else "",
        mined_at=row.mined_at if row is not None else None,
        version=_version(row),
    )


# --- Mining ---


async def _mine_orgs(
    work: list[tuple[str, list[Mining]]], clock: PassClock, result: MiningPassResult
) -> None:
    """Mine each org's ripe rows in turn, until the pass's read time or a stop ends it."""
    from server.memory.app.decision_extract import no_model_error

    why = ""
    if error := no_model_error():
        # A missing key is a fault; the supervisor runs no pass under LOOM_LLM_PROVIDER=none.
        log.warning("%s: no decisions mined: %s", WORKER, error)
        why = "no_model"
    off: frozenset[str] = frozenset()
    try:
        off = await customer.switched_off_orgs()
    except customer.SwitchUnread as e:
        # Fail closed: no org's documents are mined until the switch is read.
        log.info("%s: no decisions mined: %s", WORKER, e)
        why = why or "switch_unread"
    for org, ready in work:
        if result.stop or not clock.time_for_one():
            return
        try:
            await mine_batch(org, ready, clock, result, why or _off(org, off))
        except Exception as e:  # noqa: BLE001 — one org's mining must not stop the others
            log.warning("%s: mining in %s failed: %s", WORKER, org, e)
            result.errors.append(f"{org}: mining {type(e).__name__}")


async def mine_batch(
    org: str, ready: list[Mining], clock: PassClock, result: MiningPassResult, why: str = ""
) -> None:
    """Mine the ripe rows of `ready` (one `ripe_batch` for all of them), each source's
    newest said first, up to MINING_CONCURRENCY sources at once, each under its own lease.
    With `why` (the org's switch is off or unread, or no model) the rows wait with it."""
    rows = await store.ripe_batch(org, [m.sid for m in ready], utc_now(), BATCH)
    if not rows:
        return
    by_source: dict[str, list[MiningRow]] = defaultdict(list)
    for r in rows:
        by_source[r.source_id].append(r)
    sources = [m for m in ready if m.sid in by_source]
    if why:
        for m in sources:
            await _wait_all(org, by_source[m.sid], why, result)
        return
    heads = await _heads(org, rows)
    notices = await _notices(org, sources)
    budgets = await open_budgets(
        org, [(m.src.namespace, m.sid, m.budget_usd) for m in sources], utc_now()
    )
    facets = await _facets(org, sources, by_source)
    gate = asyncio.Semaphore(MINING_CONCURRENCY)

    async def one(m: Mining) -> None:
        async with gate:
            if not result.stop:
                turn = _Turn(m, notices.get(m.sid), budgets[m.sid], facets)
                await _mine_source(turn, by_source[m.sid], heads, clock, result)

    await asyncio.gather(*(one(m) for m in sources))


@dataclass(frozen=True)
class _Turn:
    """One source as a pass mines it: why a channel's documents are held back, its budget
    for the pass, the facets of its chosen documents an exclusion rule names and, for a
    source of a rolling kind, how its copies were judged under its turn lease
    (`_rolling_ready`)."""

    m: Mining
    notice: Callable[[str], slack_domain.MiningHold] | None
    budget: TurnBudget
    # (document namespace, address) -> facet -> values: only the excluded facets' values.
    facets: Mapping[tuple[str, str], Mapping[str, Sequence[str]]]
    # The window the copies were judged by (None: not rolling then), and the keys of those
    # that wait for it.
    window: rolling.Rolling | None = None
    late: frozenset[tuple[str, str]] = frozenset()

    def not_mined(self, row: MiningRow, head: MiningHead) -> str:
        """Why the source's options leave the document out ('' when they do not)."""
        return mining.not_mined_for(
            self.m.options,
            self.m.src.kind,
            row.source_uri,
            head["tags"],
            self.facets.get((row.doc_namespace, row.source_uri), {}),
        )


async def _facets(
    org: str, sources: Sequence[Mining], by_source: Mapping[str, Sequence[MiningRow]]
) -> dict[tuple[str, str], dict[str, list[str]]]:
    """(document namespace, address) -> facet -> values of the chosen rows of each source
    with exclusion rules, of the facets those rules name: one keyed read per facet named."""
    wanted: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for m in sources:
        for facet, _values in m.options.exclude:
            wanted[facet].update((r.doc_namespace, r.source_uri) for r in by_source[m.sid])
    found: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(dict)
    for facet, items in sorted(wanted.items()):
        held = await document_facets.items_facets(
            org, sorted(items), limit=_FACET_VALUES_READ, field=facet
        )
        for item, by_field in held.items():
            found[item].update(by_field)
    return found


async def _heads(org: str, rows: Sequence[MiningRow]) -> dict[tuple[str, str], MiningHead]:
    """The heads of the chosen rows' documents with their chunks' liveness, read once."""
    by_ns: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_ns[r.doc_namespace].add(r.source_uri)
    found: dict[tuple[str, str], MiningHead] = {}
    for ns, uris in sorted(by_ns.items()):
        for h in await documents.mining_heads(org, ns, sorted(uris), searchable=True):
            found[(ns, h["source_uri"])] = h
    return found


async def _notices(
    org: str, sources: Sequence[Mining]
) -> dict[str, Callable[[str], slack_domain.MiningHold]]:
    """source id -> why each of its channels' documents is held back (`slack.mining_hold_of`),
    for the chat sources of `sources`, from their sync states' follow members."""
    from server.knowledge.app import slack_sources  # it imports the sync

    chats: dict[str, list[KnowledgeSource]] = defaultdict(list)
    for m in sources:
        if m.src.kind == CHAT_KIND:
            chats[m.src.namespace].append(m.src)
    holds: dict[str, Callable[[str], slack_domain.MiningHold]] = {}
    for ns, srcs in sorted(chats.items()):
        states = await slack_sources.follow_states(org, ns, srcs)
        for s in srcs:
            holds[s.source_id] = slack_domain.mining_hold_of(
                states.get(s.source_id) or {}, source_mines=True
            )
    return holds


def _off(org: str, off: frozenset[str]) -> str:
    return "switched_off" if org in off else ""


async def _mine_source(
    turn: _Turn,
    rows: list[MiningRow],
    heads: dict[tuple[str, str], MiningHead],
    clock: PassClock,
    result: MiningPassResult,
) -> None:
    """Mine one source's chosen rows in order under its lease, as the source's work
    (`as_source`: its tenant's model calls, the sync's writer actor, which wrote the
    decisions mined before), a source of a rolling kind's once they are judged by its
    registration as it reads then and their mined ranges are recorded (`_rolling_ready`);
    a busy lease leaves them to the process that holds it, and the rows a stop leaves are
    chosen again. A spent budget queues the source's ripe rows (`_queue`)."""
    src = turn.m.src
    if _HELD.left((src.org, src.namespace)) > 0:
        await _wait_all(src.org, rows, "held", result)
        return
    try:
        async with leases.cluster_lease(
            lease_name(src.org, src.source_id), ttl_s=MINING_LEASE_TTL_S
        ) as lease:
            with (
                as_source(src, WORKER),
                source_context.for_source(src.source_id, operation=f"worker.{WORKER}"),
            ):
                # The kind, not the pass's read: a source attested then may be rolling now.
                if rolling.rolling_kind(src.kind) and not is_worker_source(src):
                    if (ready := await _rolling_ready(src, rows, clock)) is None:
                        return
                    heads, judged = ready
                    turn = dataclasses.replace(turn, window=judged.window, late=judged.late)

                def may_write() -> bool:
                    return lease.held and not pass_context.stop_requested()

                for n, row in enumerate(rows):
                    if result.stop or not clock.time_for_one():
                        return
                    head = heads.get((row.doc_namespace, row.source_uri))
                    why = await _mine_row(turn, row, head, clock, may_write, result)
                    if why in (mining.QUEUED_SPENT, mining.QUEUED_PAUSED):
                        await _queue(src, rows[n:], why, result)
                    elif why and why != "-":
                        await _wait_all(src.org, rows[n:], why, result)
                    if why:
                        return
    except (leases.LeaseBusy, leases.LeaseLost):
        return
    except Exception as e:  # noqa: BLE001 — one source's failure must not stop the others
        log.warning("%s: mining %s/%s failed: %s", WORKER, src.namespace, src.name, e)
        result.errors.append(f"{src.namespace}/{src.name}: mining {type(e).__name__}")
        result.tally.handled(src, kind=type(e).__name__, failed_whole=True)


async def _mine_row(
    turn: _Turn,
    row: MiningRow,
    head: MiningHead | None,
    clock: PassClock,
    may_write: Callable[[], bool],
    result: MiningPassResult,
) -> str:
    """Mine or settle one row: '' to go on with the source's next row, else why this row
    and the source's later ones are left ('-' when no reason is recorded; a budget's
    reason queues them)."""
    src, org = turn.m.src, turn.m.src.org
    if head is None or head["gone"]:
        await store.forget(org, row.doc_namespace, [row.source_uri])
        result.forgotten += 1
        return ""
    revision = mining.mined_revision(head)
    if (why := await _not_now(turn, row, head, revision, result)) is not None:
        return why
    pass_context.check_stop()
    read_s = clock.read_deadline - time.monotonic()
    spend = _Spend()
    try:
        report = await asyncio.create_task(
            _mine_one(src, row.source_uri, clock.read_deadline, may_write, spend)
        )
    except LLMDisabledError:
        await _record(turn.budget, spend, None)
        result.stop = "no_model"  # its client refused under a `none` applied since
        return "-"
    except Exception as e:  # noqa: BLE001 — one document's failure must not stop the others
        log.warning("%s: mining %s failed: %s", WORKER, row.source_uri, e)
        await _failed(src, row, revision, f"failed:{type(e).__name__}", spend.usd, result)
        await _record(turn.budget, spend, None)
        return ""
    await _record(turn.budget, spend, report)
    spent = spend.usd
    if report.error and settings.llm_disabled():
        result.stop = "no_model"
        return "-"
    # A wait, not a try: what it wrote stays, and the row stays open.
    if report.write_stopped:
        if pass_context.stop_requested():
            result.stop = "stopped"
        return "-"  # else the lease is lost: its holder mines the source now
    if (held := report.held) is not None:
        if isinstance(held, customer.GROUP_HOLDS):
            _HELD.hold([(org, src.namespace)], hold_seconds(held))
            return "held"
        result.stop = f"held:{held.code}"
        result.errors.append(f"{src.namespace}/{src.name}: mining held:{held.code}")
        return "-"
    if report.out_of_time and read_s >= clock.full_read_s:
        # It had all the read time a pass gives and did not finish: no pass will do.
        result.tally.handled(src, kind="too_large_for_pass")
        result.given_up += 1
        gave_up = _at(row, revision, state="failed", reason="too_large_for_pass")
        await _settle(org, row, dataclasses.replace(gave_up, spent_usd=spent))
    elif counts_as_try(report):
        log.warning(
            "%s: mining %s: %s",
            WORKER,
            row.source_uri,
            report.error or "; ".join(report.refused + [d.reason for d in report.dropped]),
        )
        reason = "out_of_time" if report.out_of_time else "not_run" if report.error else "refused"
        await _failed(src, row, revision, reason, spent, result)
    else:
        result.tally.handled(src)
        result.mined += 1
        result.flagged += len(report.flagged)
        mined = _at(row, revision, state="mined", reason="")
        await _settle(
            org,
            row,
            dataclasses.replace(
                mined, tries=0, mined_revision=revision, mined_at=utc_now(), spent_usd=spent
            ),
        )
    return ""


async def _not_now(
    turn: _Turn, row: MiningRow, head: MiningHead, revision: str, result: MiningPassResult
) -> str | None:
    """Settle a row that is not mined at `revision`, or say why the source mines nothing
    now, as `_mine_row` answers; None when the document is to be mined."""
    m, org = turn.m, turn.m.src.org
    if revision == row.mined_revision:
        await _settle(org, row, _at(row, revision, state="mined", reason=""))
        return ""
    if left_out := turn.not_mined(row, head):
        result.left_out += 1
        await _settle(org, row, _at(row, revision, state="skipped", reason=left_out))
        return ""
    if mining.machine_authored(head):
        result.skipped += 1
        await _settle(org, row, _at(row, revision, state="skipped", reason="machine_authored"))
        return ""
    if not head["searchable"]:
        # Its chunks are written after its row, or embedded again: it waits, never given up.
        result.waiting += 1
        await _settle(org, row, _waited(row, revision, "not_searchable"))
        return ""
    notice = turn.notice
    if notice is not None and (hold := notice(slack_domain.channel_of(row.source_uri))):
        result.waiting += 1
        await _settle(org, row, _waited(row, revision, _HOLD_REASONS[hold]))
        return ""
    if (row.doc_namespace, row.source_uri) in turn.late:
        # A rolling copy whose decisions could come due before the pass's writes end: it
        # waits with no read of the cap, the registration or the budget, never queued.
        result.waiting += 1
        await _settle(org, row, _waited(row, revision, mining.ROLLING_WINDOW))
        return ""
    if settings.llm_disabled():
        result.stop = "no_model"  # applied mid-pass: the rest waits with no try spent
        return "-"
    if await _over_cap(m.src):
        return "over_cap"
    if not await _still_mines(m, turn.window):
        # Turned off, or its window changed, since its copies were judged: no later document.
        return "-"
    # After the cap and the holds, which leave the rows waiting: checked before every
    # document, with this pass's spend for the source counted.
    return turn.budget.left().reason or None


# Why a chat document waits for its channel's notice, by `slack.mining_hold`'s answer.
_HOLD_REASONS = {"notice": "pending_notice", "no_entry": "no_entry"}


async def _rolling_ready(
    src: KnowledgeSource, rows: Sequence[MiningRow], clock: PassClock
) -> tuple[dict[tuple[str, str], MiningHead], _Judged] | None:
    """For the chosen `rows` of `src`, a source of a rolling kind, under its turn lease
    (`source_turn`, LeaseBusy while a sync turn or the governance pass's sweep holds it):
    their heads, read again so a copy a turn derived since the pass chose it is mined at
    its new revision and one removed since is forgotten, and the copies judged by the
    source's registration as it reads now (`_judged`): a source attested then records no
    range, and a rolling one has the rows whose copies wait (`_windowed`). Every other
    copy's revision is recorded first, in one write of the source's sync state, judged
    again under the namespace's sources lease as every write of it is, which is taken only
    when there is a range to add: the sweep, which rewrites the ranges from its own read
    under the turn lease, never drops one. The turn lease is let go before the mining, and
    the range of each copy mined comes due only past the pass's writes and the slack a
    slowed write is given (`PassClock.writes_end`), so the sweep reads each edge mined from
    it before it drops the range. A revision recorded and not mined adds nothing to stamp,
    and a turn that derives a copy again before it is mined leaves its decisions citing a
    revision no range holds, which the sweep stamps at its next read of every edge, no
    later than the due time of the revision recorded before it. None when the source is
    gone or its sources lease stays busy, which leaves its rows to a later pass."""
    from server.knowledge.app import sources as source_ops  # it imports the sync

    ends = clock.writes_end()
    async with source_turn(src, WORKER), contextlib.AsyncExitStack() as held:
        heads = await _heads(src.org, rows)
        judged = await _judged(src, heads, ends)
        if judged is not None and judged.mined is not None:
            try:
                await held.enter_async_context(source_ops.sources_lease(src.org, src.namespace))
            except OverloadedError:
                return None  # busy past its wait
            judged = await _judged(src, heads, ends)
            if judged is not None and judged.mined is not None:
                await source_store.write_state(
                    src.org,
                    src.namespace,
                    src.name,
                    source_id=src.source_id,
                    state_value=judged.state_value,
                    detail=judged.detail | {rolling.MINED_KEY: judged.mined},
                )
    return None if judged is None else (heads, judged)


class _Judged(NamedTuple):
    """A source's chosen copies judged by its registration and sync state: its rolling
    window (None: not rolling), and under it (`_windowed`) the keys of those that wait, the
    state's value and detail, and the mined ranges with every other copy's revision added,
    None when they hold them all."""

    window: rolling.Rolling | None
    late: frozenset[tuple[str, str]]
    state_value: str
    detail: dict[str, Any]
    mined: dict[str, Any] | None


async def _judged(
    src: KnowledgeSource, heads: Mapping[tuple[str, str], MiningHead], ends: datetime
) -> _Judged | None:
    """The copies `heads` of `src` judged by the source's registration and sync state as
    they read now, so a window shortened or an attestation withdrawn since the pass read
    the source counts, and a source attested since records no range; None when the source
    is gone."""
    from server.knowledge.app import sources as source_ops  # it imports the sync

    with sequential_reads():
        fresh = await source_ops.current_native_source(src)
        if fresh is None:
            return None
        states = await source_store.read_states(
            src.org, src.namespace, {src.name: src.source_id}, maps=True
        )
    current = states.get(src.name) or {}
    detail = json_object(current.get("detail", ""))
    late: frozenset[tuple[str, str]] = frozenset()
    mined: dict[str, Any] | None = None
    if (window := rolling.rolling_of(fresh)) is not None:
        late, mined = _windowed(heads, detail, window, ends)
    return _Judged(window, late, current.get("state_value", ""), detail, mined)


def _windowed(
    heads: Mapping[tuple[str, str], MiningHead],
    detail: Mapping[str, Any],
    window: rolling.Rolling,
    ends: datetime,
) -> tuple[frozenset[tuple[str, str]], dict[str, Any] | None]:
    """Of a rolling source's copies `heads`, under its sync state `detail`: the keys of
    those whose decisions could come due by `ends`, when the pass's writes are taken to
    have ended (`PassClock.writes_end`), which wait for a turn to derive them again or the
    sweep to remove them, and the mined ranges (`rolling.MINED_KEY`) with every other
    copy's revision and derivation time added (`rolling.record_mined`); None for ranges
    that hold them all. A copy is judged by the range that holds its revision once
    recorded (`rolling.stamp_at`): its own, at its `rolling.mined_at` time counted from the
    clock's start, or an older one that holds it already; a copy with no derivation time
    and no range waits."""
    since = parse_iso_aware(detail.get(rolling.SINCE_KEY))
    stored = detail.get(rolling.MINED_KEY)
    mined = dict(stored) if isinstance(stored, dict) else {}
    late: set[tuple[str, str]] = set()
    added: dict[str, list[list[Any]]] = {}
    for key, head in heads.items():
        if head["gone"]:
            continue
        uri, revision = head["source_uri"], head["revision"]
        ranges = rolling.mined_ranges(added.get(uri, mined.get(uri)))
        at = rolling.mined_at(parse_iso_aware(head["derived_at"]), since)
        more = ranges if at is None else rolling.record_mined(ranges, revision, at)
        # `stamp_at` answers `ends` itself for a revision no range holds.
        if rolling.stamp_at(more, revision, window, ends) <= ends:
            late.add(key)
        elif more != ranges:
            added[uri] = rolling.stored_ranges(more)
    return frozenset(late), (mined | added) if added else None


def counts_as_try(report: ExtractReport) -> bool:
    """Whether the run failed in a way a later run may not: it could not run, a window
    or a retire step was refused or lost, or a write was refused for a reason of the
    moment. A refusal every run gets (a blacklisted decision, a pinned peer) is not:
    the document is settled with the rest of its decisions written."""
    transient = [d for d in report.dropped if d.refused and not d.permanent]
    return bool(report.error or report.refused or transient)


@dataclass(slots=True)
class _Spend:
    """What one document's mining spent on model calls, filled once its run ends, a failed
    run's included."""

    usd: float = 0.0
    calls: int = 0


async def _record(budget: TurnBudget, spend: _Spend, report: ExtractReport | None) -> None:
    """Record one document's spend against its source's budget: its lineage calls
    (`report`) apart from the rest, which is mining. A row that cannot be written leaves
    the spend counted for the rest of the pass alone."""
    lineage_usd = report.lineage_usd if report is not None else 0.0
    lineage_calls = report.lineage_calls if report is not None else 0
    try:
        await budget.record(
            mining_spend.MINING,
            max(spend.usd - lineage_usd, 0.0),
            max(spend.calls - lineage_calls, 0),
        )
        await budget.record(mining_spend.LINEAGE, lineage_usd, lineage_calls)
    except Exception as e:  # noqa: BLE001 — a spend row that cannot be written must not fail the mined document
        log.warning("%s: spend of %s unrecorded: %s", WORKER, budget.source_id, e)


async def _queue(
    src: KnowledgeSource, rows: Sequence[MiningRow], why: str, result: MiningPassResult
) -> None:
    """Queue the source's ripe rows for its spent or paused budget (`why`): the chosen
    `rows` left, and every pending row of the source ripe now, so its queued count holds
    them all. None is dropped: a later pass chooses them with the pending ones."""
    result.queued += len(rows)
    await store.queue_ripe(src.org, src.source_id, utc_now(), why, time.time_ns())
    await _wait_all(src.org, rows, why, result, state="queued", count=False)


async def _mine_one(
    src: KnowledgeSource,
    uri: str,
    read_deadline: float,
    may_write: Callable[[], bool],
    spend: _Spend,
) -> ExtractReport:
    """`extract_document` on one document, its spend billed to the source's namespace,
    which the cap reads, and kept in `spend`, whether the run ends or raises. Run as its
    own task, so the cost accumulator it binds leaves the pass's own as it was. Once its
    writes finished, the decisions it recorded from a held document that quote a person a
    speaker erasure keeps out go (`speaker_saga.after_mined`): memory is not held."""
    from server.core.background import TaskSet
    from server.erasure.app import speaker_saga  # it imports this plane's app modules
    from server.memory.app.decision_extract import extract_document, finish_writes
    from server.workers.cost_event import emit_worker_cost_event_for

    started = time.monotonic()
    acc = cost_accumulator.begin_op()
    writes = TaskSet()
    try:
        report = await extract_document(
            src.org,
            src.namespace,
            uri,
            dry_run=False,
            read_deadline=read_deadline,
            may_write=may_write,
            writes=writes,
            # `_mine_row` left out the documents the channels' notices hold back.
            notice_checked=True,
            # The worker records a rolling source's mined ranges itself (`_rolling_ready`),
            # judging by the source as it reads then, and again before each document
            # (`_still_mines`), whether one is needed: a copy stamped while its source was
            # rolling, of a source whose terms were attested since, needs none.
            rolling_ok=True,
        )
    finally:
        try:
            # A write unit a cancel left running bills to this accumulator (its task
            # copied this context): wait for this run's, so their spend is in the row.
            await finish_writes(writes)
        finally:
            spend.usd, spend.calls = acc.cost_usd, acc.llm_calls
            emit_worker_cost_event_for(
                org=src.org, namespace=src.namespace, operation=f"worker.{WORKER}", started=started
            )
    await speaker_saga.after_mined(src.org, src.namespace, uri)
    return report


async def _over_cap(src: KnowledgeSource) -> bool:
    """Whether the worker's own spend in the namespace reached its share of the cap, or
    the whole cap is spent; a cap that cannot be read counts as reached. The calls
    finished so far are flushed first, so the read sees them."""
    from server.observability.budget import namespace_over_cap
    from server.observability.events import get_emitter

    await get_emitter().flush_now()
    return await namespace_over_cap(
        src.org,
        src.namespace,
        operation=f"worker.{WORKER}",
        share=float(settings.knowledge_source_sync_cap_share),
        fail_open=False,
    )


async def _still_mines(m: Mining, window: rolling.Rolling | None) -> bool:
    """Whether the source still mines as its registration and controls read now, under the
    rolling `window` its copies were judged by (`_rolling_ready`): an attestation withdrawn
    or a window changed since would mine a copy with no range, or past its range's due."""
    src = m.src
    with sequential_reads():
        fresh = await source_store.get_source(src.org, src.namespace, src.name)
        if fresh is None or fresh.source_id != src.source_id:
            return False
        rows = (
            await controls_store.read_controls(src.org, src.namespace, [src.name])
            if is_assigned(fresh)
            else {}
        )
    return rolling.rolling_of(fresh) == window and mining.mines(
        fresh, _mining_json(fresh, rows.get(src.name))
    )


def _at(row: MiningRow, revision: str, *, state: str, reason: str) -> MiningRow:
    """`row` at `revision` in `state`: its tries and waits count anew at a new revision."""
    same = revision == row.revision
    return dataclasses.replace(
        row,
        revision=revision,
        state=state,
        reason=reason,
        tries=row.tries if same else 0,
        waits=row.waits if same else 0,
    )


def _waited(row: MiningRow, revision: str, reason: str) -> MiningRow:
    """`row` waiting for `reason` at `revision`, chosen again after `mining.wait_s` of its
    waits there: no try counted."""
    waited = _at(row, revision, state="waiting", reason=reason)
    ripe = utc_now() + timedelta(seconds=mining.wait_s(waited.waits))
    return dataclasses.replace(waited, waits=min(waited.waits + 1, 65_535), ripe_at=ripe)


async def _failed(
    src: KnowledgeSource,
    row: MiningRow,
    revision: str,
    reason: str,
    spent: float,
    result: MiningPassResult,
) -> None:
    """One more failed try at `revision`; the row is given up after
    `failures.GIVE_UP_PASSES`, until its document is written again."""
    after = _at(row, revision, state="pending", reason=reason)
    tries = after.tries + 1
    result.tally.handled(src, kind=reason)
    result.failed += 1
    if tries >= failures.GIVE_UP_PASSES:
        result.given_up += 1
        after = dataclasses.replace(after, state="failed")
    await _settle(src.org, row, dataclasses.replace(after, tries=min(tries, 255), spent_usd=spent))


async def _wait_all(
    org: str,
    rows: Sequence[MiningRow],
    why: str,
    result: MiningPassResult,
    *,
    state: str = "waiting",
    count: bool = True,
) -> None:
    """Record why the chosen `rows` were not mined (`state`, `why`), where it changed and
    no other write reached the row since it was chosen: each stays ripe and is chosen
    again."""
    if count:
        result.waiting += len(rows)
    changed = [r for r in rows if (r.state, r.reason) != (state, why)]
    current = await store.rows_of(org, [r.key for r in changed])
    await store.write(
        org,
        [
            dataclasses.replace(r, state=state, reason=why, version=_version(r))
            for r in changed
            if (c := current.get(r.key)) is not None and c.version == r.version
        ],
    )


async def _settle(org: str, chosen: MiningRow, after: MiningRow) -> None:
    """Write `after`, the outcome of the row as it was chosen (`chosen`), unless another
    write reached the row since: a document removed meanwhile keeps no row, and one the
    scan made pending again at a newer revision stays pending, recording what was mined."""
    current = (await store.rows_of(org, [chosen.key])).get(chosen.key)
    if current is None:
        return
    if current.version != chosen.version:
        if after.state != "mined" or current.revision == after.revision:
            return
        after = dataclasses.replace(
            current, mined_revision=after.mined_revision, mined_at=after.mined_at
        )
    await store.write(org, [dataclasses.replace(after, version=_version(current))])


__all__ = [
    "BACKFILL_PAGE",
    "BACKFILL_PAGES",
    "BATCH",
    "CURSOR_NS",
    "DISCOVERY_PAGE",
    "DISCOVERY_PAGES",
    "MINING_CONCURRENCY",
    "WORKER",
    "Mining",
    "MiningPassResult",
    "backfilling",
    "counts_as_try",
    "discover",
    "lease_name",
    "mine_batch",
    "mining_sources",
    "pending_row",
    "run_pass",
]
