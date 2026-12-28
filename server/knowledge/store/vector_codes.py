"""The statements and rows of a content shard's vector search: code rows, centre
generations, bitmap rows and their rebuild (docs/architecture/content-shards.md#code-rows).
Each statement runs on the shard's client (`ch.ContentShardClient`), which sends it as a
decision, and starts with its marker.

A statement that reads a content table by key, any but `vector_codes` and
`vector_centres`, which searches scan, carries `KEYED_READ`: a miss then reads only its
keys' blocks, a granule in each part whose range brackets a key, in parallel on the
server's pool for remote reads. A background scan keeps the defaults, which read long
ranges in fewer requests.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final
from uuid import UUID

import numpy as np

from server.core import ch, ch_params, governance_journal
from server.knowledge.domain.access_groups import (
    PRINCIPAL_ALL,
    PRINCIPAL_NAMESPACE,
    BitmapRow,
    Group,
    Member,
    bitmap_entries,
    bitmap_rows,
)
from server.knowledge.domain.vector_lists import FINE, Centres, Generation, centres_of

# The settings of a read by key of a content table on object storage: 64 KiB cache
# segments and reads, one read task a key, and the I/O pool's streams.
KEYED_READ: Final = {
    "filesystem_cache_boundary_alignment": 65536,
    "filesystem_cache_prefer_bigger_buffer_size": 0,
    "max_read_buffer_size_remote_fs": 65536,
    "remote_read_min_bytes_for_seek": 65536,
    "merge_tree_min_bytes_per_task_for_remote_reading": 1,
    "merge_tree_min_read_task_size": 1,
    "filesystem_prefetch_min_bytes_for_single_read_task": 1,
    "filesystem_prefetch_step_marks": 1,
    "allow_asynchronous_read_from_io_pool_for_merge_tree": 1,
    "max_streams_for_merge_tree_reading": 256,
}

# Each generation of the namespace's centres on the shard, by model: whether its complete
# row is stored, and its rows' newest `ins_time`, which a recomputed centre moves.
_GENERATIONS = (
    "/* content:vector_generations */ SELECT model, generation, max(complete) AS complete, "
    "max(ins_time) AS newest FROM vector_centres "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} GROUP BY model, generation"
)
# A generation's fine centres, the newest row of each list: a recompute inserts a centre's
# new row before it deletes the old one.
_CENTRES = (
    "/* content:vector_centres */ SELECT list, centre, scale FROM vector_centres "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} AND model = {model:String} "
    "AND generation = {generation:UInt8} AND level = {level:UInt8} AND complete = 0 "
    "ORDER BY list, ins_time DESC LIMIT 1 BY list"
)
# The stored vectors of versions a batch codes again, named content version first, as
# `vectors`' key leads, so each version's rows are read from the parts holding it.
_TO_CODE = (
    "/* content:vectors_to_code */ SELECT hex(doc_key) AS doc_key_hex, content_version, chunk, "
    "model, vector FROM vectors WHERE content_version IN {versions:Array(UInt64)} "
    "AND org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} "
    "AND (doc_key, content_version) IN {keys:Array(Tuple(FixedString(16), UInt64))} "
    "AND model IN {models:Array(String)} LIMIT 1 BY content_version, doc_key, chunk, model"
)

# The bitmap rows holding any of the indexes given.
_HOLDERS = (
    "/* content:bitmap_holders */ SELECT hex(principal) AS principal_hex, source "
    "FROM access_principal_groups WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} "
    "GROUP BY principal, source "
    "HAVING bitmapHasAny(groupBitmapMergeState(groups), bitmapBuild({indexes:Array(UInt32)}))"
)
# The groups those rows may hold: every group of a source whose principal 0 or `ALL` row is
# rebuilt, and every group naming a principal whose own row is.
_REBUILT_GROUPS = (
    "/* content:bitmap_rebuild_groups */ SELECT DISTINCT hex(access_group) AS group_hex, "
    "group_index, source_id, namespace_wide FROM access_groups "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} "
    "AND (source_id IN {sources:Array(UUID)} OR access_group IN ("
    "SELECT access_group FROM access_members WHERE org_id = {org_id:UInt64} "
    "AND ns_id = {ns_id:UInt64} AND principal IN {principals:Array(FixedString(16))}))"
)
_REBUILT_MEMBERS = (
    "/* content:bitmap_rebuild_members */ SELECT hex(access_group) AS group_hex, "
    "hex(principal) AS principal_hex, max(fetch_only) AS fetch_only FROM access_members "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} "
    "AND principal IN {principals:Array(FixedString(16))} GROUP BY access_group, principal"
)
# The namespace's code rows on the shard by group index: a count over every generation and
# model, so the counts stay an upper bound.
_CODED = (
    "/* content:bitmap_rebuild_counts */ SELECT group_index, count() AS n FROM vector_codes "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} GROUP BY group_index"
)
_DELETE_BITMAPS = (
    "/* content:bitmap_rebuild */ DELETE FROM access_principal_groups "
    "WHERE org_id = {org_id:UInt64} AND ns_id = {ns_id:UInt64} "
    "AND (principal, source) IN {keys:Array(Tuple(FixedString(16), UUID))}"
)


def _key(org_id: int, ns_id: int) -> dict[str, Any]:
    return {"org_id": org_id, "ns_id": ns_id}


def code_row(
    org_id: int,
    ns_id: int,
    model: str,
    list_: int,
    doc_key: bytes,
    content_version: int,
    chunk: int,
    code: Sequence[int],
    group_index: int,
) -> dict[str, Any]:
    """The `vector_codes` row of a chunk version under `model`: its sign code's words, its
    IVF list and its version's access-group index, with the ids and no identity strings."""
    return {
        **_key(org_id, ns_id),
        "model": model,
        "list": list_,
        "doc_key": doc_key,
        "content_version": content_version,
        "chunk": chunk,
        "code": list(code),
        "group_index": group_index,
    }


def bitmap_row(org_id: int, ns_id: int, row: BitmapRow) -> dict[str, Any]:
    """The `access_principal_groups` row of `row`: its indexes go in `indexes`, which the
    table folds into `groups`."""
    return {
        **_key(org_id, ns_id),
        "principal": row.principal,
        "source": row.source,
        "indexes": list(row.indexes),
        "row_count": row.row_count,
    }


async def generations(client: ch.ContentShardClient, org_id: int, ns_id: int) -> list[Generation]:
    """Every generation of the namespace's centres on the shard, under each model: one
    small read of `vector_centres` by its key's prefix."""
    rows = await client.query_all(_GENERATIONS, _key(org_id, ns_id))
    return [
        Generation(str(r["model"]), int(r["generation"]), bool(r["complete"]), r["newest"])
        for r in rows
    ]


async def centres(
    client: ch.ContentShardClient, org_id: int, ns_id: int, model: str, generation: int
) -> Centres:
    """Generation `generation`'s fine centres under `model`, the newest row of each list."""
    rows = await client.query_all(
        _CENTRES,
        {**_key(org_id, ns_id), "model": model, "generation": generation, "level": FINE},
    )
    return centres_of(generation, [(int(r["list"]), r["centre"], float(r["scale"])) for r in rows])


@dataclass(frozen=True)
class StoredChunk:
    """A chunk version's stored vector of record under a model, as a code row needs it."""

    doc_key: bytes
    content_version: int
    chunk: int
    model: str
    values: np.ndarray  # int8


async def vectors_of(
    client: ch.ContentShardClient,
    org_id: int,
    ns_id: int,
    versions: Collection[tuple[bytes, int]],
    models: Sequence[str],
) -> list[StoredChunk]:
    """The stored vectors under `models` of each of `versions` (doc_key, content_version),
    one a chunk and model: a read by key, which names each version's content version
    first."""
    found: list[StoredChunk] = []
    for part in ch_params.chunks(sorted(set(versions))):
        params = {
            **_key(org_id, ns_id),
            "versions": sorted({cv for _, cv in part}),
            "keys": part,
            "models": list(models),
        }
        rows = await client.query_all(_TO_CODE, params, settings=KEYED_READ)
        found += [
            StoredChunk(
                bytes.fromhex(str(r["doc_key_hex"])),
                int(r["content_version"]),
                int(r["chunk"]),
                str(r["model"]),
                np.asarray(r["vector"], dtype=np.int8),
            )
            for r in rows
        ]
    return found


def _rebuilt(
    holders: set[tuple[bytes, UUID]],
    groups: Iterable[Mapping[str, Any]],
    members: Mapping[bytes, list[Member]],
    coded: Mapping[int, int],
) -> list[BitmapRow]:
    """The holders' rows recomputed from the groups the namespace keeps, as a batch writes
    them (`bitmap_entries`); a holder no group names any more gets no row."""
    entries = []
    for g in groups:
        gid = bytes.fromhex(str(g["group_hex"]))
        group = Group(
            gid,
            UUID(str(g["source_id"])),
            namespace_wide=bool(g["namespace_wide"]),
            members=tuple(members.get(gid, ())),
        )
        entries += [
            e
            for e in bitmap_entries(group, int(g["group_index"]))
            if (e.principal, e.source) in holders
        ]
    return bitmap_rows(entries, coded)


async def rebuild_bitmaps(
    client: ch.ContentShardClient, org_id: int, ns_id: int, indexes: Collection[int]
) -> int:
    """After the compaction pass deleted the groups that held `indexes`, under the writer
    leases it holds: delete every bitmap row holding one of them and insert it again from
    the groups the namespace keeps and their members, each with its count of the
    namespace's code rows under its indexes, so a take that issues one of those indexes
    again finds no bitmap holding it. An aggregate bitmap drops no index, so a row is
    deleted whole. The rows rebuilt."""
    if not indexes:
        return 0
    key = _key(org_id, ns_id)
    found = await client.query_all(_HOLDERS, {**key, "indexes": sorted(indexes)})
    holders = {(bytes.fromhex(str(r["principal_hex"])), UUID(str(r["source"]))) for r in found}
    if not holders:
        return 0
    sources = sorted({s for p, s in holders if p in (PRINCIPAL_ALL, PRINCIPAL_NAMESPACE)})
    principals = sorted({p for p, _ in holders} - {PRINCIPAL_ALL, PRINCIPAL_NAMESPACE})
    scope = {**key, "sources": sources, "principals": principals}
    groups = await client.query_all(_REBUILT_GROUPS, scope)
    members: dict[bytes, list[Member]] = {}
    for r in await client.query_all(_REBUILT_MEMBERS, scope):
        principal = bytes.fromhex(str(r["principal_hex"]))
        group = bytes.fromhex(str(r["group_hex"]))
        members.setdefault(group, []).append(Member(principal, bool(r["fetch_only"])))
    coded = {int(r["group_index"]): int(r["n"]) for r in await client.query_all(_CODED, key)}
    rows = _rebuilt(holders, groups, members, coded)
    with governance_journal.not_journalled("knowledge.bitmap_rebuild"):
        await client.execute(_DELETE_BITMAPS, {**key, "keys": sorted(holders)})
    await client.insert("access_principal_groups", [bitmap_row(org_id, ns_id, r) for r in rows])
    return len(rows)
