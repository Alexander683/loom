"""`loom.decision_mining`: the mining state of each document a mining source stores
(`server.knowledge.app.decision_mining` writes it; docs/features/knowledge.md#mining-decisions).

One row per (source, document address), a ReplacingMergeTree on `version`: a write sends
the whole row, and every read is `FINAL`. A row holds the document's address, the
revision to mine and where its mining stands, never its text. It has no TTL: a row leaves
with its document (`forget`) or with its namespace (the erasure step).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final

from server.core import governance_journal
from server.core.datetimes import as_aware_utc
from server.core.repo_base import _CHClient, _default_client, query_all_sliced
from server.knowledge.domain.mining import QUEUED_SPENT

TABLE: Final = "loom.decision_mining"
# The states of a row not settled at its revision: chosen once ripe.
OPEN_STATES: Final = ("pending", "queued", "waiting")
# `source_id` as stored: an alias of that name would stand for the column in the WHERE
# clause, and a text compared with a UUID list matches nothing.
_COLUMNS = (
    "namespace, source_id, doc_namespace, source_uri, revision, "
    "origin, said_at, ripe_at, state, reason, tries, waits, mined_revision, mined_at, "
    "spent_usd, version"
)
_OPEN = "state IN ('pending', 'queued', 'waiting')"
# A chat document waiting for its channel's notice, or for the channel's entry: not counted
# as pending, since it may not be mined yet.
_HELD = "(state = 'waiting' AND reason IN ('pending_notice', 'no_entry'))"
# The version of a row a statement writes again from the stored one: past it, and past
# the version the caller read the clock for. The stored rows are filtered in an inner
# query, so a replaced column never stands for the stored one in the filter.
_NEXT_VERSION = "greatest(version + 1, {v:UInt64}) AS version"


@dataclass(frozen=True, slots=True)
class MiningRow:
    """One document's mining state, as stored."""

    namespace: str  # the source's namespace, where its decisions are written
    source_id: str
    doc_namespace: str  # where the document is stored
    source_uri: str
    revision: str  # the revision to mine (`mining.mined_revision`)
    origin: str
    said_at: datetime
    ripe_at: datetime
    state: str  # `OPEN_STATES`, `mined`, `skipped` or `failed`
    reason: str = ""
    tries: int = 0
    waits: int = 0
    mined_revision: str = ""
    mined_at: datetime | None = None
    spent_usd: float = 0.0
    version: int = 0

    @property
    def key(self) -> tuple[str, str, str]:
        return self.source_id, self.doc_namespace, self.source_uri


def _row(r: dict[str, Any]) -> MiningRow:
    return MiningRow(
        namespace=str(r["namespace"]),
        source_id=str(r["source_id"]),
        doc_namespace=str(r["doc_namespace"]),
        source_uri=str(r["source_uri"]),
        revision=str(r["revision"]),
        origin=str(r["origin"]),
        said_at=as_aware_utc(r["said_at"]),
        ripe_at=as_aware_utc(r["ripe_at"]),
        state=str(r["state"]),
        reason=str(r["reason"]),
        tries=int(r["tries"]),
        waits=int(r["waits"]),
        mined_revision=str(r["mined_revision"]),
        mined_at=as_aware_utc(r["mined_at"]) if r.get("mined_at") is not None else None,
        spent_usd=float(r["spent_usd"]),
        version=int(r["version"]),
    )


async def rows_of(
    org: str, keys: Sequence[tuple[str, str, str]], *, ch: _CHClient | None = None
) -> dict[tuple[str, str, str], MiningRow]:
    """The rows of `keys` (source id, document namespace, address) that exist: keyed reads
    of a form field's worth of keys each. No key, no read."""
    rows = await query_all_sliced(
        ch or _default_client(),
        f"SELECT {_COLUMNS} FROM {TABLE} FINAL WHERE org = {{org:String}} AND "
        "(source_id, doc_namespace, source_uri) IN {keys:Array(Tuple(UUID, String, String))}",
        {"org": org, "keys": sorted(set(keys))},
        "keys",
    )
    found = [_row(r) for r in rows]
    return {r.key: r for r in found}


async def write(org: str, rows: Sequence[MiningRow], *, ch: _CHClient | None = None) -> None:
    """Store `rows` whole, each with the version the caller gave it."""
    if rows:
        await (ch or _default_client()).insert(
            TABLE, [{"org": org, **dataclasses.asdict(r)} for r in rows]
        )


async def ripe_batch(
    org: str,
    source_ids: Sequence[str],
    now: datetime,
    limit: int,
    *,
    ch: _CHClient | None = None,
) -> list[MiningRow]:
    """Up to `limit` open rows of each of `source_ids` that are ripe at `now`, each
    source's newest said first: one statement for every source."""
    if not source_ids:
        return []
    rows = await (ch or _default_client()).query_all(
        f"SELECT {_COLUMNS} FROM {TABLE} FINAL WHERE org = {{org:String}} "
        f"AND source_id IN {{ids:Array(UUID)}} AND {_OPEN} "
        "AND ripe_at <= {now:DateTime64(3, 'UTC')} "
        "ORDER BY source_id, said_at DESC, doc_namespace, source_uri "
        "LIMIT {per:UInt32} BY source_id LIMIT {all:UInt32}",
        {
            "org": org,
            "ids": sorted(set(source_ids)),
            "now": now,
            "per": limit,
            "all": limit * len(set(source_ids)),
        },
    )
    return [_row(r) for r in rows]


@dataclass(frozen=True, slots=True)
class Counts:
    """One source's documents by where their mining stands."""

    pending: int = 0  # not mined at their revision yet and not held: open rows
    mined: int = 0
    failed: int = 0  # given up on until written again
    last_mined_at: datetime | None = None
    reason: str = ""  # the newest reason of a row that waits or failed
    # Chat documents waiting for their channel's notice (`pending_notice`), or for an
    # entry of their channel (`no_entry`).
    held_notice: int = 0
    held_no_entry: int = 0
    # Documents waiting for the source's daily mining budget: counted in `pending`.
    queued: int = 0


async def counts(
    org: str, source_ids: Sequence[str], *, ch: _CHClient | None = None
) -> dict[str, Counts]:
    """source id -> its `Counts`, for each of `source_ids` with a row: one statement for
    every source."""
    if not source_ids:
        return {}
    rows = await (ch or _default_client()).query_all(
        "SELECT source_id, "
        f"countIf({_OPEN} AND NOT {_HELD}) AS pending, countIf(state = 'mined') AS mined, "
        "countIf(state = 'failed') AS failed, max(mined_at) AS last_mined_at, "
        "argMaxIf(reason, version, reason != '' AND "
        f"({_OPEN} OR state = 'failed')) AS newest_reason, "
        "countIf(state = 'waiting' AND reason = 'pending_notice') AS held_notice, "
        "countIf(state = 'waiting' AND reason = 'no_entry') AS held_no_entry, "
        "countIf(state = 'queued') AS queued "
        f"FROM {TABLE} FINAL WHERE org = {{org:String}} AND source_id IN {{ids:Array(UUID)}} "
        "GROUP BY source_id",
        {"org": org, "ids": sorted(set(source_ids))},
    )
    return {
        str(r["source_id"]): Counts(
            pending=int(r["pending"]),
            mined=int(r["mined"]),
            failed=int(r["failed"]),
            last_mined_at=as_aware_utc(r["last_mined_at"]) if r["last_mined_at"] else None,
            reason=str(r["newest_reason"]),
            held_notice=int(r["held_notice"]),
            held_no_entry=int(r["held_no_entry"]),
            queued=int(r["queued"]),
        )
        for r in rows
    }


async def queued_counts(
    org: str, source_ids: Sequence[str], *, ch: _CHClient | None = None
) -> dict[str, int]:
    """source id -> its documents waiting for its daily mining budget, for each of
    `source_ids` with any: one statement for every source."""
    if not source_ids:
        return {}
    rows = await (ch or _default_client()).query_all(
        f"SELECT toString(source_id) AS sid, count() AS n FROM {TABLE} FINAL "
        "WHERE org = {org:String} AND source_id IN {ids:Array(UUID)} AND state = 'queued' "
        "GROUP BY source_id",
        {"org": org, "ids": sorted(set(source_ids))},
    )
    return {str(r["sid"]): int(r["n"]) for r in rows}


async def queued_past(
    org: str, source_ids: Sequence[str], before: datetime, *, ch: _CHClient | None = None
) -> list[str]:
    """The sources of `source_ids` with a document queued by a spent budget since before
    `before`: one statement for every source. A row's version is its write's wall clock in
    nanoseconds, and a queued row is not written again while it stays queued, so its
    version is when it was queued; `ripe_at` is not, since a backlog's documents were ripe
    long before a budget queued them. A source paused at a budget of 0 waits on purpose
    and is not one."""
    if not source_ids:
        return []
    rows = await (ch or _default_client()).query_all(
        f"SELECT toString(source_id) AS sid FROM {TABLE} FINAL "
        "WHERE org = {org:String} AND source_id IN {ids:Array(UUID)} "
        "AND state = 'queued' AND reason = {spent:String} "
        "GROUP BY source_id HAVING min(version) < {before:UInt64} "
        "ORDER BY sid",
        {
            "org": org,
            "ids": sorted(set(source_ids)),
            "spent": QUEUED_SPENT,
            "before": int(before.timestamp() * 1_000_000) * 1_000,
        },
    )
    return [str(r["sid"]) for r in rows]


async def queue_ripe(
    org: str,
    source_id: str,
    now: datetime,
    reason: str,
    version: int,
    *,
    ch: _CHClient | None = None,
) -> None:
    """Queue every pending row of the source that is ripe at `now`, for `reason`: one
    statement that writes each such row again whole, every column a later build added
    included, its version past the stored one."""
    await (ch or _default_client()).execute(
        f"INSERT INTO {TABLE} SELECT * REPLACE ('queued' AS state, {{reason:String}} AS reason, "
        f"{_NEXT_VERSION}) FROM (SELECT * FROM {TABLE} FINAL WHERE org = {{org:String}} "
        "AND source_id = {sid:UUID} AND state = 'pending' "
        "AND ripe_at <= {now:DateTime64(3, 'UTC')})",
        params={"org": org, "sid": source_id, "now": now, "reason": reason, "v": version},
    )


async def reopen(
    org: str, source_id: str, reasons: Sequence[str], version: int, *, ch: _CHClient | None = None
) -> None:
    """Make pending again every row of the source skipped for one of `reasons`, so its
    next choice judges it by the options it then holds: one statement that writes each such
    row again whole, its version past the stored one."""
    await (ch or _default_client()).execute(
        f"INSERT INTO {TABLE} SELECT * REPLACE ('pending' AS state, '' AS reason, "
        f"{_NEXT_VERSION}) FROM (SELECT * FROM {TABLE} FINAL WHERE org = {{org:String}} "
        "AND source_id = {sid:UUID} AND state = 'skipped' "
        "AND reason IN {reasons:Array(String)})",
        params={"org": org, "sid": source_id, "reasons": sorted(set(reasons)), "v": version},
    )


async def forget(
    org: str, doc_namespace: str, uris: Sequence[str], *, ch: _CHClient | None = None
) -> None:
    """Delete the rows of the documents `uris` of `doc_namespace`, whichever source holds
    them: a lightweight delete the address's bloom index serves. A housekeeping delete of
    the worker's own state, which records nothing (`knowledge.decision_mining`)."""
    if not uris:
        return
    with governance_journal.not_journalled("knowledge.decision_mining"):
        await (ch or _default_client()).execute(
            f"DELETE FROM {TABLE} WHERE org = {{org:String}} AND doc_namespace = {{ns:String}} "
            "AND source_uri IN {uris:Array(String)}",
            params={"org": org, "ns": doc_namespace, "uris": sorted(set(uris))},
        )


__all__ = [
    "OPEN_STATES",
    "TABLE",
    "Counts",
    "MiningRow",
    "counts",
    "forget",
    "queue_ripe",
    "queued_counts",
    "queued_past",
    "reopen",
    "rows_of",
    "ripe_batch",
    "write",
]
