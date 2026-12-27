"""A derived shadow's coded copy: its fill, its re-stamp, and whether a search reads it.

Every chunk write copies a shadow's chunks into `loom.chunk_ivf`, each row in its chunk's
label set (`vi.copy_set_id`), so the label sets a reader holds there are key ranges of
the copy. No build before `vector_copy.SHADOW_COPY_MIGRATION` wrote a shadow's copy rows,
and an older build still writes a shadow's chunks with none, so a shadow's copy holds
every chunk only once a fill has copied what it lacks while every live process runs that
migration. Until then a search scans the shadow's chunks, which keep their vectors
(`vector_copy.drops_vector`).

- **Fill.** After the daily copy count (`vector_copy_state`), whose read lists every
  namespace that holds live chunk vectors of the serving model, each listed shadow of an
  org that takes work and that is not filled yet has the copy rows its chunks lack copied
  (`copy_repo.fill_shadow`). Then its copy rows that no writer stamped move into their
  label set (the re-stamp, `copy_repo.restamp_shadow`): a copy written before its label
  set was known, such as an embedding rebuild's of an older build, holds them in set 0,
  which every read's ranges include, so such a row is served before the re-stamp and
  after it. Then its target's row of it says `ready` (`methods.SHADOW_COPY_SLOT`): no
  state row is written under a shadow's name (`methods.state_address`). Each statement
  that writes copy rows records its start on that row first, which an erasure waits out
  (`saga_steps.wait_out_copy_fill`): one that read a chunk before the erasure's delete
  would write its copy row back after it.
- **Again.** A filled shadow is filled again while a process below the migration has
  beaten since the pass before (`instances.read_below`), or in the day before this
  process's first pass: such a process writes a shadow's chunks with no copy row. Nothing
  runs while one is live; the count then comes back sooner (`Filled.waiting`).
- **Read.** A search reads a shadow through its copy, by its key ranges, where its
  target's row says `ready` and every live process runs the migration (`filled`), and
  scans its chunks elsewhere.

The statements run under the tag `vector.shadow.restamp`.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Final

from server.core import governance_journal, instances, naming, org_registry
from server.core.ch import get_client, query_tag
from server.core.error_summary import error_summary
from server.core.logging_config import log_value
from server.core.vectors.index import domain as vi
from server.core.vectors.index import methods
from server.core.vectors.index import state as index_state
from server.knowledge.domain import vector_copy
from server.knowledge.domain.vector_index import DOCUMENT_INDEX
from server.knowledge.store import vector_copy as copy_repo
from server.workers import pass_context

log = logging.getLogger(__name__)

QUERY_TAG: Final = "vector.shadow.restamp"
SLOT: Final = methods.SHADOW_COPY_SLOT
# How far back a process below the migration is looked for on a process's first pass:
# the time between two counts.
_FIRST_LOOK_S: Final = 86_400.0
# The times the row keeps from the one before.
_TIMES: Final = (vi.FILL_STARTED_AT, vi.READY_AT)

# When this process's last pass looked for a process below the migration
# (`time.monotonic()`), None before its first.
_looked: float | None = None


def reset() -> None:
    """Tests only."""
    global _looked
    _looked = None


@dataclass
class Filled:
    """What one pass did: its outcomes by name, and whether it waited for a process below
    the migration, so the count comes back sooner."""

    outcome: Counter[str] = field(default_factory=Counter)
    waiting: bool = False


async def filled(
    org: str, values: index_state.SlotValues | None, targets: Iterable[str]
) -> set[str]:
    """Those of `targets` whose shadow a search reads through its copy: its row says
    `ready` in `values`, the org's slot values, and every live process runs the
    migration. None of them with unread values."""
    if values is None:
        return set()
    marked = {t for t in targets if values.get((t, SLOT), "") == vi.READY}
    if not marked or not await instances.fleet_at_cached(vector_copy.SHADOW_COPY_MIGRATION):
        return set()
    return marked


async def fill(
    model: str, counted: Mapping[tuple[str, str], int], refused: Collection[str] | None
) -> Filled:
    """The pass over the shadows of `counted`, the count's namespaces that hold live chunk
    vectors of `model`, for the orgs that take work (module docstring)."""
    global _looked
    shadows = sorted(key for key in counted if naming.is_shadow(key[1]))
    shadows = [(org, ns) for org, ns in shadows if org_registry.takes_work(org, refused)]
    out = Filled()
    if not shadows:
        return out
    age_ms, live = await instances.read_below(get_client(), vector_copy.SHADOW_COPY_MIGRATION)
    if live:
        out.waiting = True
        out.outcome["shadow.waiting"] = len(shadows)
        return out
    now = time.monotonic()
    since_s = _FIRST_LOOK_S if _looked is None else now - _looked
    again = age_ms <= (since_s + instances.live_window_s()) * 1000
    _looked = now
    held = await index_state.read_slots(DOCUMENT_INDEX, [SLOT])
    ready = {(str(r["org"]), str(r["namespace"])) for r in held if r["value"] == vi.READY}
    width = await copy_repo.copy_width()
    with query_tag(QUERY_TAG):
        for org, shadow in shadows:
            marked = (org, naming.target_of(shadow)) in ready
            if marked and not again:
                continue
            done = await fill_one(org, shadow, model=model, width=width, mark=not marked)
            out.outcome[done] += 1
    return out


async def fill_one(org: str, shadow: str, *, model: str, width: int, mark: bool) -> str:
    """Fill one shadow's copy and re-stamp it, then mark its target's row `ready` with
    `mark`; the outcome's name. Each statement's start is recorded on that row first, its
    value kept. A failure is the shadow's alone: it is tried again next pass, and its
    search scans its chunks meanwhile."""
    target = naming.target_of(shadow)
    detail = json.dumps({"model": model}, sort_keys=True)

    async def write(value: str, stamp: str) -> None:
        await index_state.write_slot(
            DOCUMENT_INDEX,
            org,
            target,
            SLOT,
            value,
            detail=detail,
            keep=_TIMES,
            stamp=(stamp,),
            actor=DOCUMENT_INDEX.actor,
        )

    async def started() -> None:
        await write("" if mark else vi.READY, vi.FILL_STARTED_AT)

    try:
        copied = await copy_repo.fill_shadow(org, shadow, model=model, width=width, started=started)
        with governance_journal.not_journalled("knowledge.shadow_copy"):
            moved = await copy_repo.restamp_shadow(org, shadow, model=model, started=started)
        if mark:
            await write(vi.READY, vi.READY_AT)
    except Exception as e:  # noqa: BLE001 — one shadow's fill must not cost the others theirs
        pass_context.note_failure(e, "shadow copy")
        log.warning(
            "shadow copy of %s/%s: not filled: %s",
            log_value(org),
            log_value(target),
            error_summary(e),
        )
        return "shadow.failed"
    if copied or moved:
        log.info(
            "shadow copy of %s/%s: %d rows copied, %d stamped",
            log_value(org),
            log_value(target),
            copied,
            moved,
        )
    return "shadow.filled"
