"""The statements that keep an access mirror's access sets (`loom.vector_access_sets`)
and the set id of its copy rows (`loom.chunk_ivf.set_id`) in step with its documents'
access lists (`server/core/vectors/index/access_sets.py`).

- `ensure`: a chunk write's sets, before its copy rows, so a stamped row's set has its
  keys. A set whose newest row is older than `FRESH_S` is written again with its rows,
  so the orphan delete of `refresh`, which spares a set younger than `ORPHAN_GRACE_S`,
  never deletes a set a write is about to use.
- `refresh`, once a sync turn: each set's copy rows, set 0's, and the delete of the
  sets no copy row holds.
- `restamp`: a document whose list changed and whose text did not keeps its chunks, so
  its copy rows move to the new set: copied there, then deleted from the old ones.
- `stamp_drift`: a bounded audit of the copy rows whose set is not their document's, which
  repairs a lost re-stamp and stamps the rows a writer left in set 0.

Every statement reads and writes one mirror's rows and serves none to a caller.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final

from server.core.ch import decision_settings
from server.core.ch_writes import committed_insert_settings
from server.core.repo_base import _CHClient, _default_client
from server.core.retention_stamps import STAMP_COLUMNS
from server.core.vectors.index.access_sets import TABLE, access_set_id_sql
from server.knowledge.domain.vector_copy import COPY_COLUMNS

# A set written longer ago than this is written again before a write uses it.
FRESH_S: Final = 1800  # not a setting: half of ORPHAN_GRACE_S, the margin a write takes
# A set no copy row holds is deleted only once its newest row is this old.
ORPHAN_GRACE_S: Final = 3600  # not a setting: far past one chunk write's duration
# The copy rows the audit repairs in one turn, by (document, set).
AUDIT_ROWS: Final = 1000  # not a setting: what one turn's upkeep may spend
AUDIT_SECONDS: Final = 30  # not a setting: the audit's statement time

_MIRROR: Final = "org = {org:String} AND namespace = {ns:String}"
_NOW_NS: Final = "toUInt64(toUnixTimestamp64Nano(now64(9)))"

_HELD: Final = (
    f"SELECT set_id, rows, version < {_NOW_NS} - {{fresh_ns:UInt64}} AS stale "
    f"FROM {TABLE} FINAL WHERE {_MIRROR} AND set_id IN {{ids:Array(UInt64)}}"
)

# The rows of each set, of the serving model, where they changed; then set 0's.
COUNT_SETS: Final = (
    "INSERT INTO loom.vector_access_sets (org, namespace, set_id, keys, rows) "
    "SELECT s.org, s.namespace, s.set_id, s.keys, c.n "
    f"FROM (SELECT org, namespace, set_id, keys, rows FROM {TABLE} FINAL "
    f"WHERE {_MIRROR} AND set_id != 0) AS s "
    "INNER JOIN (SELECT set_id, count() AS n FROM loom.chunk_ivf "
    f"WHERE {_MIRROR} AND embedding_model = {{model:String}} GROUP BY set_id) AS c "
    "USING (set_id) WHERE s.rows != c.n"
)
COUNT_UNSTAMPED: Final = (
    "INSERT INTO loom.vector_access_sets (org, namespace, set_id, keys, rows) "
    "SELECT {org:String}, {ns:String}, 0, [], count() FROM loom.chunk_ivf "
    f"WHERE {_MIRROR} AND embedding_model = {{model:String}} AND set_id = 0"
)
DELETE_ORPHANS: Final = (
    f"DELETE FROM loom.vector_access_sets WHERE {_MIRROR} AND set_id != 0 "
    f"AND version < {_NOW_NS} - {{grace_ns:UInt64}} "
    "AND set_id NOT IN (SELECT DISTINCT set_id FROM loom.chunk_ivf "
    f"WHERE {_MIRROR})"
)

# A re-stamp: the documents' copy rows of the old sets copied into the new one, but those
# the new one holds already (a re-stamp cut short between its two statements), each row
# with its own stamps; then the old rows deleted.
_ADDRESSES: Final = "source_uri IN {uris:Array(String)}"
_COPIED: Final = ", ".join(
    "{new:UInt64}" if c == "set_id" else c for c in (*COPY_COLUMNS, *STAMP_COLUMNS)
)
RESTAMP_COPY: Final = (
    f"INSERT INTO loom.chunk_ivf ({', '.join((*COPY_COLUMNS, *STAMP_COLUMNS))}) "
    f"SELECT {_COPIED} FROM loom.chunk_ivf "
    f"WHERE {_MIRROR} AND set_id IN {{old:Array(UInt64)}} AND {_ADDRESSES} "
    "AND (embedding_model, source_uri, chunk_idx, doc_version) NOT IN ("
    "SELECT embedding_model, source_uri, chunk_idx, doc_version FROM loom.chunk_ivf "
    f"WHERE {_MIRROR} AND set_id = {{new:UInt64}} AND {_ADDRESSES})"
)
RESTAMP_DELETE: Final = (
    f"DELETE FROM loom.chunk_ivf WHERE {_MIRROR} AND set_id IN {{old:Array(UInt64)}} "
    f"AND {_ADDRESSES} SETTINGS lightweight_deletes_sync = 2"
)

# The copy rows whose set is not the one their live document's access keys name, by
# document and set, with that document's keys.
STAMP_DRIFT: Final = (
    "SELECT c.source_uri AS source_uri, c.set_id AS held, any(d.want) AS want, "
    "any(d.keys) AS keys "
    f"FROM (SELECT DISTINCT source_uri, set_id FROM loom.chunk_ivf WHERE {_MIRROR}) AS c "
    "INNER JOIN (SELECT source_uri, access_keys AS keys, "
    f"{access_set_id_sql('access_keys')} AS want FROM loom.documents FINAL "
    f"WHERE {_MIRROR} AND superseded_at IS NULL) AS d USING (source_uri) "
    "WHERE c.set_id != d.want GROUP BY c.source_uri, c.set_id LIMIT {n:UInt32}"
)


def _mirror(org: str, namespace: str) -> dict[str, Any]:
    return {"org": org, "ns": namespace}


async def ensure(
    org: str,
    namespace: str,
    sets: Mapping[int, Sequence[str]],
    *,
    ch: _CHClient | None = None,
) -> None:
    """A row of each of `sets` (set id -> keys) in the mirror `namespace`, written where
    there is none, rows 0, and where the newest is older than `FRESH_S`, with its rows.
    Set 0 is no list's and takes none."""
    wanted = {s: list(keys) for s, keys in sets.items() if s}
    if not wanted:
        return
    client = ch or _default_client()
    held = await client.query_all(
        _HELD,
        params={**_mirror(org, namespace), "ids": sorted(wanted), "fresh_ns": FRESH_S * 10**9},
        settings=decision_settings(),
    )
    fresh = {int(r["set_id"]) for r in held if not r["stale"]}
    counted = {int(r["set_id"]): int(r["rows"]) for r in held}
    rows = [
        {"org": org, "namespace": namespace, "set_id": s, "keys": keys, "rows": counted.get(s, 0)}
        for s, keys in sorted(wanted.items())
        if s not in fresh
    ]
    if rows:
        await client.insert(TABLE, rows, settings=committed_insert_settings())


async def refresh(org: str, namespace: str, *, model: str, ch: _CHClient | None = None) -> None:
    """The mirror's sets counted again: each set's copy rows of `model`, set 0's, then
    the sets no copy row holds deleted once past `ORPHAN_GRACE_S`."""
    client = ch or _default_client()
    params = {**_mirror(org, namespace), "model": model}
    await client.execute(COUNT_SETS, params=params)
    await client.execute(COUNT_UNSTAMPED, params=params)
    await client.execute(
        DELETE_ORPHANS, params={**_mirror(org, namespace), "grace_ns": ORPHAN_GRACE_S * 10**9}
    )


async def restamp(
    org: str,
    namespace: str,
    old: Sequence[int],
    new: int,
    source_uris: Sequence[str],
    *,
    ch: _CHClient | None = None,
) -> None:
    """The copy rows of `source_uris` in the sets `old` moved to the set `new`."""
    moved = sorted(set(old) - {new})
    if not moved or not source_uris:
        return
    client = ch or _default_client()
    params = {**_mirror(org, namespace), "old": moved, "new": new, "uris": sorted(source_uris)}
    await client.execute(RESTAMP_COPY, params=params)
    await client.execute(RESTAMP_DELETE, params=params)


async def stamp_drift(
    org: str, namespace: str, *, ch: _CHClient | None = None
) -> list[dict[str, Any]]:
    """Up to `AUDIT_ROWS` (document, set) pairs of the mirror whose copy rows' set
    (`held`) is not their live document's (`want`, with its `keys`)."""
    return await (ch or _default_client()).query_all(
        STAMP_DRIFT,
        params={**_mirror(org, namespace), "n": AUDIT_ROWS},
        settings={"max_execution_time": AUDIT_SECONDS},
    )
