"""The statements of observed access (docs/architecture/document-sources.md, Observed
access): `loom.knowledge_source_presenters`, one row per (org, source id, person),
replaced by a higher version, of each person who presents their own connected account to
an observed source; `loom.knowledge_presenter_listing`, the items each listing of a
presenter held; and `loom.knowledge_presenter_sets`, the distinct presenter sets a mirror's
observed copies name.

`presenter_row` builds every column of a row, the one builder a write goes through. A
read takes a person's own rows (`own_rows`), every row of one source (`source_rows`) or
the rows of some people on it (`people_rows`), or counts the people who present to one
source (`joined_count`); each decides what a person
may do or read, so they run as decision reads with sequential consistency, which finds a
row a write committed a moment ago on another replica. A listing is written a page at a
time under its pass id (`listing_row`, `write_listing`); the source's current listings,
one pass id per presenter, are read back grouped by address (`current_addresses`), the
presenters whose current listing holds one address (`listing_holders`), and the
addresses one listing held that a later one did not (`dropped_addresses`). A read
of a page of observed copies asks which of their sets name the reader (`sets_naming`). A
source's rows leave with it (`delete_of_source`)."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from typing import Any, Final

from server.core import ch_params
from server.core.ch import decision_reads, own_write_reads, query_tag
from server.core.ch_writes import committed_insert_settings
from server.core.datetimes import as_aware_utc
from server.core.repo_base import _CHClient, _default_client
from server.knowledge.domain.observed import (
    JOINED_STATES,
    FirstListingState,
    ListedAddress,
    PresenterState,
)

TABLE: Final = "loom.knowledge_source_presenters"
LISTING_TABLE: Final = "loom.knowledge_presenter_listing"
SETS_TABLE: Final = "loom.knowledge_presenter_sets"
# What `last_complete_listing_at` holds before a presenter's first complete listing.
NEVER: Final = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class PresenterRow:
    """Every column of a presenter row but the identity tuple's agent, user and session,
    which `_columns` fills. `namespace` is the source's, `person` the person's login
    handle."""

    org: str
    namespace: str
    source_id: str
    person: str
    connection_id: str
    consented_at: datetime
    notice_version: int
    state: str
    version: int
    single_presenter_opt_in: bool = False
    opt_in_spaces: tuple[str, ...] = field(default_factory=tuple)
    first_listing_state: str = FirstListingState.IN_PROGRESS
    complete_pass: str = ""
    last_complete_listing_at: datetime = NEVER
    listing_failed_at: datetime | None = None
    # Of the current listing, as the pass that last counted it: the items stored for the
    # presenter, and those held back because only they list them and they did not opt in.
    readable_count: int = 0
    held_back_count: int = 0


def presenter_row(
    org: str,
    namespace: str,
    source_id: str,
    person: str,
    *,
    connection_id: str,
    consented_at: datetime,
    notice_version: int,
    version: int,
    state: str = PresenterState.PRESENTING,
    single_presenter_opt_in: bool = False,
    opt_in_spaces: Sequence[str] = (),
) -> PresenterRow:
    """A presenter row of `person` on the source, as a present writes it: no listing yet
    (`first_listing_state` in progress, never listed), its opt-in spaces sorted without
    repeats."""
    return PresenterRow(
        org=org,
        namespace=namespace,
        source_id=source_id,
        person=person,
        connection_id=connection_id,
        consented_at=consented_at,
        notice_version=notice_version,
        state=str(state),
        version=version,
        single_presenter_opt_in=single_presenter_opt_in,
        opt_in_spaces=tuple(sorted(set(opt_in_spaces))),
    )


def _columns(row: PresenterRow) -> dict[str, Any]:
    """Every column of the table for `row`; `user_id` names its person, as the identity
    tuple does, and no agent or session writes one."""
    values = asdict(row)
    values["opt_in_spaces"] = list(row.opt_in_spaces)
    values["single_presenter_opt_in"] = int(row.single_presenter_opt_in)
    values["state"] = str(row.state)
    values["first_listing_state"] = str(row.first_listing_state)
    return {**values, "agent": "-", "user_id": row.person, "session_id": "-"}


async def write(rows: Sequence[PresenterRow], *, ch: _CHClient | None = None) -> None:
    """Store `rows`, committed before this returns, so the next read on any replica finds
    them."""
    if not rows:
        return
    await (ch or _default_client()).insert(
        TABLE, [_columns(r) for r in rows], settings=committed_insert_settings()
    )


_SELECTED: Final = (
    "namespace, source_id, person, connection_id, consented_at, notice_version, state, "
    "version, single_presenter_opt_in, opt_in_spaces, first_listing_state, complete_pass, "
    "last_complete_listing_at, listing_failed_at, readable_count, held_back_count"
)


def _row(org: str, r: dict[str, Any]) -> PresenterRow:
    """A stored row; its times aware UTC, as ClickHouse reads them back naive."""
    return PresenterRow(
        org=org,
        namespace=str(r["namespace"]),
        source_id=str(r["source_id"]),
        person=str(r["person"]),
        connection_id=str(r["connection_id"]),
        consented_at=as_aware_utc(r["consented_at"]),
        notice_version=int(r["notice_version"]),
        state=str(r["state"]),
        version=int(r["version"]),
        single_presenter_opt_in=bool(r["single_presenter_opt_in"]),
        opt_in_spaces=tuple(r["opt_in_spaces"] or ()),
        first_listing_state=str(r["first_listing_state"]),
        complete_pass=str(r["complete_pass"]),
        last_complete_listing_at=as_aware_utc(r["last_complete_listing_at"]),
        listing_failed_at=as_aware_utc(r["listing_failed_at"]),
        readable_count=int(r["readable_count"]),
        held_back_count=int(r["held_back_count"]),
    )


async def own_rows(
    org: str,
    source_ids: Collection[str],
    persons: Collection[str],
    *,
    ch: _CHClient | None = None,
) -> dict[str, PresenterRow]:
    """The latest row of each of `source_ids` that one of `persons` holds, by source id:
    a person's own rows, read on the sort key. None of either reads nothing."""
    if not source_ids or not persons:
        return {}
    with query_tag("knowledge.presenters.own"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT {_SELECTED} FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id IN {ids:Array(String)} AND person IN {persons:Array(String)} "
            "ORDER BY source_id, version DESC LIMIT 1 BY source_id",
            params={"org": org, "ids": sorted(source_ids), "persons": sorted(persons)},
        )
    return {str(r["source_id"]): _row(org, r) for r in found}


async def source_rows(
    org: str, source_id: str, *, ch: _CHClient | None = None
) -> list[PresenterRow]:
    """The latest row of every person who ever presented to the source, stopped ones
    included, by person: what a listing pass reads, on the sort key's prefix."""
    with query_tag("knowledge.presenters.source"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT {_SELECTED} FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id = {id:String} ORDER BY person",
            params={"org": org, "id": source_id},
        )
    return [_row(org, r) for r in found]


async def people_rows(
    org: str, source_id: str, persons: Collection[str], *, ch: _CHClient | None = None
) -> list[PresenterRow]:
    """The latest row on the source of each of `persons` who ever presented to it, stopped
    ones included, by person, read on the sort key: one row a person at most. None of
    `persons` reads nothing."""
    wanted = sorted(set(persons))
    if not wanted:
        return []
    with query_tag("knowledge.presenters.people"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT {_SELECTED} FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id = {id:String} AND person IN {persons:Array(String)} "
            "ORDER BY person LIMIT {limit:UInt32}",
            params={"org": org, "id": source_id, "persons": wanted, "limit": len(wanted)},
        )
    return [_row(org, r) for r in found]


async def joined_count(
    org: str, source_id: str, *, besides: str, ch: _CHClient | None = None
) -> int:
    """How many people other than `besides` present to the source: rows in one of
    `JOINED_STATES`, read on the sort key's prefix."""
    with query_tag("knowledge.presenters.count"), decision_reads(), own_write_reads():
        row = await (ch or _default_client()).query_one(
            f"SELECT count() AS n FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id = {id:String} AND person != {besides:String} "
            "AND state IN {joined:Array(String)}",
            params={
                "org": org,
                "id": source_id,
                "besides": besides,
                "joined": sorted(str(s) for s in JOINED_STATES),
            },
        )
    return int(row["n"]) if row else 0


@dataclass(frozen=True, slots=True)
class ListingRow:
    """One item one listing of a presenter held: its address as the kind's sync writes
    it and its last edit (None when the upstream gave none)."""

    org: str
    namespace: str
    source_id: str
    presenter: str
    pass_id: str
    address: str
    edited_at: datetime | None
    listed_at: datetime


def _listing_columns(row: ListingRow) -> dict[str, Any]:
    """Every column of the listing table for `row`; `user_id` names the presenter."""
    return {**asdict(row), "agent": "-", "user_id": row.presenter, "session_id": "-"}


async def write_listing(rows: Sequence[ListingRow], *, ch: _CHClient | None = None) -> None:
    """Store a page of a listing, committed before this returns: the pass moves the
    presenter's pointer to it only once every page is in."""
    if not rows:
        return
    await (ch or _default_client()).insert(
        LISTING_TABLE, [_listing_columns(r) for r in rows], settings=committed_insert_settings()
    )


def _passes(current: Mapping[str, str]) -> list[tuple[str, str]]:
    """The (presenter, pass id) pairs of `current`, sorted: one bound parameter."""
    return sorted(current.items())


async def current_addresses(
    org: str,
    source_id: str,
    current: Mapping[str, str],
    *,
    after: str = "",
    limit: int,
    ch: _CHClient | None = None,
) -> list[ListedAddress]:
    """The next `limit` addresses after `after`, in address order, that one of the
    source's `current` listings (presenter -> the pass id of their current listing)
    holds: each with the presenters whose listing holds it, sorted, its latest edit and
    the presenter who listed it first. One statement groups the listings' rows by
    address, so no presenter's rows are read apart. None of `current` reads nothing."""
    if not current:
        return []
    with query_tag("knowledge.presenters.listed"), decision_reads():
        found = await (ch or _default_client()).query_all(
            "SELECT address, arraySort(groupUniqArray(presenter)) AS presenters, "
            "max(edited_at) AS edited_at, argMin(presenter, listed_at) AS first "
            f"FROM {LISTING_TABLE} WHERE org = {{org:String}} AND source_id = {{id:String}} "
            "AND (presenter, pass_id) IN {passes:Array(Tuple(String, String))} "
            "AND address > {after:String} "
            "GROUP BY address ORDER BY address LIMIT {limit:UInt32}",
            params={
                "org": org,
                "id": source_id,
                "passes": _passes(current),
                "after": after,
                "limit": limit,
            },
        )
    return [
        ListedAddress(
            address=str(r["address"]),
            presenters=tuple(str(p) for p in r["presenters"]),
            edited_at=as_aware_utc(r["edited_at"]),
            first=str(r["first"]),
        )
        for r in found
    ]


async def listing_holders(
    org: str,
    source_id: str,
    current: Mapping[str, str],
    address: str,
    *,
    ch: _CHClient | None = None,
) -> list[str]:
    """The presenters, sorted, whose `current` listing (presenter -> the pass id of their
    current listing) holds `address`, read on the sort key. None of `current` reads
    nothing."""
    if not current:
        return []
    with query_tag("knowledge.presenters.holders"), decision_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT DISTINCT presenter FROM {LISTING_TABLE} WHERE org = {{org:String}} "
            "AND source_id = {id:String} "
            "AND (presenter, pass_id) IN {passes:Array(Tuple(String, String))} "
            "AND address = {address:String} ORDER BY presenter",
            params={"org": org, "id": source_id, "passes": _passes(current), "address": address},
        )
    return [str(r["presenter"]) for r in found]


async def dropped_addresses(
    org: str,
    source_id: str,
    presenter: str,
    *,
    before: str,
    now: str,
    after: str = "",
    limit: int,
    ch: _CHClient | None = None,
) -> list[str]:
    """The next `limit` addresses after `after`, in order, that the presenter's listing
    `before` held and their listing `now` does not: what a lookup decides for a kind
    whose listing is not a complete enumeration."""
    with query_tag("knowledge.presenters.dropped"), decision_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT address FROM {LISTING_TABLE} WHERE org = {{org:String}} "
            "AND source_id = {id:String} AND presenter = {presenter:String} "
            "AND pass_id = {before:String} AND address > {after:String} "
            f"AND address NOT IN (SELECT address FROM {LISTING_TABLE} "
            "WHERE org = {org:String} AND source_id = {id:String} "
            "AND presenter = {presenter:String} AND pass_id = {now:String}) "
            "ORDER BY address LIMIT {limit:UInt32}",
            params={
                "org": org,
                "id": source_id,
                "presenter": presenter,
                "before": before,
                "now": now,
                "after": after,
                "limit": limit,
            },
        )
    return [str(r["address"]) for r in found]


async def known_sets(
    org: str, mirror: str, set_ids: Collection[str], *, ch: _CHClient | None = None
) -> set[str]:
    """The ids among `set_ids` the mirror holds a presenter set of."""
    if not set_ids:
        return set()
    with query_tag("knowledge.presenters.sets"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT DISTINCT set_id FROM {SETS_TABLE} WHERE org = {{org:String}} "
            "AND mirror = {mirror:String} AND set_id IN {ids:Array(String)}",
            params={"org": org, "mirror": mirror, "ids": sorted(set_ids)},
        )
    return {str(r["set_id"]) for r in found}


async def sets_naming(
    org: str,
    mirrors: Collection[str],
    set_ids: Collection[str],
    spellings: Collection[str],
    *,
    ch: _CHClient | None = None,
) -> set[tuple[str, str]]:
    """The (mirror, set id) of each presenter set one of `mirrors` holds under one of
    `set_ids` that names one of `spellings`, a reader's own: one statement for a page of
    copies, which tests each set for the reader and never reads a set's members back, so
    it costs the same whatever a set's size. A set id a mirror does not hold names nobody
    there. None of any reads nothing."""
    if not mirrors or not set_ids or not spellings:
        return set()
    with query_tag("knowledge.presenters.named"), decision_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT DISTINCT mirror, set_id FROM {SETS_TABLE} FINAL WHERE org = {{org:String}} "
            "AND mirror IN {mirrors:Array(String)} AND set_id IN {ids:Array(String)} "
            "AND hasAny(presenters, {spellings:Array(String)})",
            params={
                "org": org,
                "mirrors": sorted(set(mirrors)),
                "ids": sorted(set(set_ids)),
                "spellings": sorted(set(spellings)),
            },
        )
    return {(str(r["mirror"]), str(r["set_id"])) for r in found}


async def sets_holding(
    org: str,
    mirror: str,
    set_ids: Collection[str],
    spellings: Collection[str],
    *,
    ch: _CHClient | None = None,
) -> dict[str, set[str]]:
    """Each presenter set the mirror holds under one of `set_ids`, with which of
    `spellings` (several people's own) it names: one statement per form field's worth of
    set ids and of spellings (`ch_params.chunks`), which never reads a set's other members
    back. A set naming none of them is left out."""
    if not set_ids or not spellings:
        return {}
    named_parts = list(ch_params.chunks(sorted(set(spellings))))
    out: dict[str, set[str]] = {}
    with query_tag("knowledge.presenters.holding"), decision_reads():
        for ids in ch_params.chunks(sorted(set(set_ids))):
            for part in named_parts:
                found = await (ch or _default_client()).query_all(
                    "SELECT set_id, arrayIntersect(presenters, {spellings:Array(String)}) "
                    f"AS named FROM {SETS_TABLE} FINAL WHERE org = {{org:String}} "
                    "AND mirror = {mirror:String} AND set_id IN {ids:Array(String)} "
                    "AND hasAny(presenters, {spellings:Array(String)})",
                    params={"org": org, "mirror": mirror, "ids": ids, "spellings": part},
                )
                for r in found:
                    out.setdefault(str(r["set_id"]), set()).update(str(n) for n in r["named"])
    return out


async def write_sets(
    org: str,
    mirror: str,
    sets: Mapping[str, Iterable[str]],
    *,
    at: datetime,
    ch: _CHClient | None = None,
) -> None:
    """Store each presenter set of `sets` (set id -> its members) under the mirror,
    committed before this returns, so a copy written to name one finds it."""
    if not sets:
        return
    rows = [
        {
            "org": org,
            "mirror": mirror,
            "set_id": set_id,
            "agent": "-",
            "user_id": "-",
            "session_id": "-",
            "presenters": sorted(set(members)),
            "created_at": at,
        }
        for set_id, members in sorted(sets.items())
    ]
    await (ch or _default_client()).insert(SETS_TABLE, rows, settings=committed_insert_settings())


async def delete_of_source(org: str, source_id: str, *, ch: _CHClient | None = None) -> None:
    """Delete every version of the source's presenter rows and every listing of it: who
    presented to it, their connection ids, listing times and what each listing held
    leave with the source. A lightweight delete on each sort key's prefix, applied on
    every replica before this returns."""
    client = ch or _default_client()
    for table in (TABLE, LISTING_TABLE):
        await client.execute(
            f"DELETE FROM {table} WHERE org = {{org:String}} AND source_id = {{id:String}}",
            params={"org": org, "id": source_id},
            settings={"lightweight_deletes_sync": 2},
        )


__all__ = [
    "LISTING_TABLE",
    "NEVER",
    "SETS_TABLE",
    "TABLE",
    "ListingRow",
    "PresenterRow",
    "current_addresses",
    "delete_of_source",
    "dropped_addresses",
    "joined_count",
    "known_sets",
    "listing_holders",
    "own_rows",
    "people_rows",
    "presenter_row",
    "sets_naming",
    "source_rows",
    "write",
    "write_listing",
    "write_sets",
]
