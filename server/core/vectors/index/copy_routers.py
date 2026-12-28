"""The centroids an `ivf` scope of a class whose copy holds the rows of `ivf` scopes alone
(memory's `loom.memory_ivf` and `loom.memory_chunk_ivf`) routes its reads by: the
generation the scope's `generation` row names while `ivf` serves it
(`methods.method_from`), loaded once per (state table, org, namespace, class, scope,
model, row value) and kept in this process, as the documents' are
(`server/knowledge/app/ivf_routers.py`).

A generation is written whole and never changed, so a loaded one stays right for as long
as the row names it; the row is read from the org's cached state. Its value carries a
token of the serve that wrote it (`methods.generation_value`), so a generation numbered
again after an erasure is another key. With no serving generation, with every index
turned off for the deployment, or when the row or the centroids cannot be read, there
are none: a read scans the scope's copy rows as one cluster. A writer stores its rows in
the fresh tier (`cid` 0), which every read probes, and the build moves them into their
clusters. Nothing here fails a read.
"""

from __future__ import annotations

from typing import Final

from server.core.logging_config import log_value
from server.core.ttl_cache import TtlCache
from server.core.vectors.index import budget, ivf, methods, vector_centroids
from server.core.vectors.index import state as index_state
from server.core.vectors.index.classes import VectorClass
from server.core.vectors.index.domain import IndexSpec
from server.core.vectors.index.router_cache import ROUTER_CACHE_SECONDS, RouterCache

# The centroids this process keeps, in bytes (`ivf_routers.ROUTER_CACHE_BYTES`).
# not a setting: a process memory bound
ROUTER_CACHE_BYTES: Final = 1 << 29

# (state table, org, namespace, class, scope of the generation row, model, row value)
Key = tuple[str, str, str, str, str, str, str]

_routers: RouterCache[Key, ivf.Centroids] = RouterCache(
    TtlCache(
        ROUTER_CACHE_SECONDS,
        name="core.copy_routers",
        maxsize=4096,
        weigh=lambda c: 0 if c is None else int(c.matrix.nbytes),
        maxweight=ROUTER_CACHE_BYTES,
    )
)


def reset_cache() -> None:
    """Tests only."""
    _routers.clear()


def generation_scope(cls: VectorClass, scope: str) -> str:
    """The scope whose `generation` row, and whose centroids, a scope reads: the one whose
    `build` row its clusters follow (`methods.build_scope`)."""
    return methods.build_scope(cls, scope, "ivf")


async def serving_value(
    spec: IndexSpec, org: str, namespace: str, cls: VectorClass, scope: str
) -> str:
    """The value of the scope's `generation` row while `ivf` serves it; '' with none,
    for another method, or when the state cannot be read."""
    values = await index_state.slot_values(spec, org)
    if values is None:
        return ""
    held = methods.method_from(values, namespace, cls, scope)
    if held.serving != "ivf":
        return ""
    slot = methods.slot("generation", cls, generation_scope(cls, scope))
    return values.get((namespace, slot), "")


async def centroids(
    spec: IndexSpec, org: str, namespace: str, cls: VectorClass, scope: str, model: str
) -> ivf.Centroids | None:
    """The scope's serving centroids of `model`, loaded through the default client into
    the process's cache; None with none to route by."""
    if budget.switched_off():
        return None
    value = await serving_value(spec, org, namespace, cls, scope)
    if not methods.generation_of(value):
        return None
    of = generation_scope(cls, scope)
    return await _routers.get(
        (spec.state_table, org, namespace, cls, of, model, value),
        lambda: load_generation(spec, org, namespace, cls, of, model=model, value=value),
        unread=f"ivf centroids of {log_value(namespace)} unread; read as one cluster",
    )


async def load_generation(
    spec: IndexSpec,
    org: str,
    namespace: str,
    cls: VectorClass,
    scope: str,
    *,
    model: str,
    value: str,
) -> ivf.Centroids | None:
    """The centroids of the generation the `generation` row's `value` names, read now,
    with the fresh tier, probes and multiplier the row records while it holds that
    value, and the settings' once it holds another; None when the table holds none of
    `model`."""
    generation = methods.generation_of(value)
    slot = methods.slot("generation", cls, scope)
    rows = await index_state.read_slots(spec, [slot], org=org, namespace=namespace)
    row = rows[0] if rows else {}
    held = await vector_centroids.read_generation(
        org, namespace, cls, scope, model=model, generation=generation
    )
    if held is None:
        return None
    detail = dict(row.get("detail") or {}) if str(row.get("value") or "") == value else {}
    return vector_centroids.centroids_of(held, generation, detail)
