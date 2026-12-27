"""Erasure statements of the access sets of access mirrors (`loom.vector_access_sets`,
`server/core/vectors/index/access_sets.py`): one row a distinct access list among a
mirror's documents, its access keys and its copy rows.

A namespace's sets go with it. A user's address key (`e:<address>`, an access list's
email entry as `access_list.access_keys` spells it) leaves every set that holds it under
any of the user's spellings: each such set is written again without it, then every
version still holding it is deleted. The set keeps its id and its other keys, so every
other reader the set admits still reads its rows. The ids are hashes of the keys and
name no one. A mirror's copy rows follow `loom.chunk_ivf`'s own steps. The user
predicate is the census's too (`server/erasure/store/census.py`), so the two never
drift.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

from server.core.ch_writes import committed_insert_settings
from server.core.repo_base import _CHClient, _default_client
from server.erasure.store.mutations import delete_scoped
from server.erasure.store.predicates import NS_EQ

ACCESS_SETS: Final = "loom.vector_access_sets"
# A set that holds an address key of one of the user's lower-cased spellings.
ACCESS_SET_USER: Final = "hasAny(keys, arrayMap(s -> concat('e:', s), {spellings:Array(String)}))"
# Each such set's newest version without the user's keys: written before the delete,
# which then takes every version that still holds one.
_SCRUBBED: Final = (
    "INSERT INTO loom.vector_access_sets (org, namespace, set_id, keys, rows) "
    "SELECT org, namespace, set_id, "
    "arrayFilter(k -> NOT has(arrayMap(s -> concat('e:', s), {spellings:Array(String)}), k), "
    "keys), rows "
    f"FROM {ACCESS_SETS} FINAL WHERE org = {{org:String}} AND {ACCESS_SET_USER}"
)


def _spellings(spellings: Sequence[str]) -> list[str]:
    return sorted({s.lower() for s in spellings if s.strip()})


async def scrub_access_sets_by_user(
    org: str, spellings: Sequence[str], *, ch: _CHClient | None = None
) -> int:
    """The address keys of `spellings` (the user's) off every access set of the org's
    mirrors that holds one. The set rows deleted."""
    params: dict[str, Any] = {"spellings": _spellings(spellings)}
    if not params["spellings"]:
        return 0
    client = ch or _default_client()

    async def rewrite(_where: str, bound: dict[str, Any]) -> None:
        await client.execute(_SCRUBBED, params=bound, settings=committed_insert_settings())

    return await delete_scoped(
        ACCESS_SETS,
        org=org,
        scope_where=ACCESS_SET_USER,
        params=params,
        ch=client,
        before_delete=rewrite,
    )


async def delete_access_sets_by_namespace(
    org: str, namespace: str | Sequence[str], *, ch: _CHClient | None = None
) -> int:
    """Every access set of the mirrors in scope. The rows deleted."""
    return await delete_scoped(
        ACCESS_SETS, org=org, scope_where=NS_EQ, params={"ns": namespace}, ch=ch
    )
