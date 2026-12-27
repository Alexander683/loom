"""A derived shadow's coded copy: its fill, its re-stamp, and whether a search reads it.

Once every live process runs `vector_copy.SHADOW_COPY_MIGRATION`, every chunk write copies
a shadow's chunks into `loom.chunk_ivf` (`chunk_writes.shadow_copied`), each row in its
chunk's label set (`vi.copy_set_id`), so the label sets a reader holds there are key
ranges of the copy. An older build writes a shadow's chunks with no copy row, and reads a
shadow's copy rows beside its chunks, so no copy row of a shadow is written while one is
live, and a shadow's copy holds every chunk only once a fill has copied what it lacks.
Until then a search scans the shadow's chunks, which keep their vectors
(`vector_copy.drops_vector`).

- **Fill.** After the daily copy count (`vector_copy_state`), whose read lists every
  namespace that holds live chunk vectors of the serving model, each listed shadow of an
  org that takes work whose target's row of it (`methods.SHADOW_COPY_SLOT`) does not say
  `ready` has the copy rows its chunks lack copied (`copy_repo.fill_shadow`),
  `copy_fill.FILL_ROWS` chunk rows a statement along their key. Then its copy rows that
  no writer stamped move into their label set (the re-stamp, `copy_repo.restamp_shadow`):
  the copy back-fill of a build before derived shadows left them in set 0, which every
  read's ranges include, so such a row is served before the re-stamp and after it. Then
  that row says `ready`: no state row is written under a shadow's name
  (`methods.state_address`). Each statement that writes copy rows records its start on
  the row first, which an erasure waits out (`saga_steps.wait_out_copy_fill`), with the
  walk's place (`CURSOR`).
- **Bounded.** The pass checks the worker's pass budget and its stop before each
  statement. A shadow it leaves keeps its place on its row, and the next pass goes on from
  it; the count comes back after `COUNT_RETRY_SECONDS` while a shadow is left unfilled
  (`Filled.pending`), the budget's or a failed fill's, and after a stopped pass.
- **Again.** A process below the migration writes a shadow's chunks with no copy row,
  and so does a writer whose fleet read is kept from while one was live. Nothing runs
  until that read has lapsed past the last beat of such a process (`Filled.waiting`).
  Once one has beaten since this process's pass before (`instances.read_below`), or
  within a count interval before its first, the row of every listed shadow is written
  unfilled first, its place dropped, and only then is the beat taken as seen: each such
  shadow's search scans its chunks until a fill from the start marks it again, and one
  whose fill fails is tried again as any unfilled shadow.
- **Read.** A search reads a shadow through its copy, by its key ranges, where its
  target's row says `ready` for the search's model and every live process runs the
  migration (`filled`), and scans its chunks elsewhere. An embedding rebuild's
  publication marks every shadow unfilled (`unmark`): the copy it publishes holds no
  shadow's rows.

The statements run under the tag `vector.shadow.restamp`.
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

from server.core import governance_journal, instances, naming, org_registry
from server.core.ch import get_client, query_tag
from server.core.error_summary import error_summary
from server.core.logging_config import log_value
from server.core.repo_base import _CHClient
from server.core.vectors.index import build, copy_fill, methods
from server.core.vectors.index import domain as vi
from server.core.vectors.index import state as index_state
from server.knowledge.domain import vector_copy
from server.knowledge.domain.vector_index import DOCUMENT_INDEX
from server.knowledge.store import vector_copy as copy_repo
from server.workers import pass_context

log = logging.getLogger(__name__)

QUERY_TAG: Final = "vector.shadow.restamp"
SLOT: Final = methods.SHADOW_COPY_SLOT
# The key of the row's detail that holds the walk's place: the address and chunk of the
# chunks' key past which the fill goes on.
CURSOR: Final = "cursor"
# The place a walk starts from.
START: Final[copy_repo.Walk] = ("", -1)
# The times the row keeps from the one before.
_TIMES: Final = (vi.FILL_STARTED_AT, vi.READY_AT)
FILLED: Final = "shadow.filled"
PENDING: Final = "shadow.pending"
FAILED: Final = "shadow.failed"

# When this process's last pass took a process below the migration as seen
# (`time.monotonic()`), None before its first.
_looked: float | None = None


def reset() -> None:
    """Tests only."""
    global _looked
    _looked = None


@dataclass
class Filled:
    """What one pass did: its outcomes by name, whether it waited for a process below the
    migration, and whether it left a shadow unfilled; either brings the count back
    sooner."""

    outcome: Counter[str] = field(default_factory=Counter)
    waiting: bool = False
    pending: bool = False


async def filled(
    org: str, values: index_state.SlotValues | None, targets: Iterable[str], *, model: str
) -> set[str]:
    """Those of `targets` whose shadow a search of `model` reads through its copy: its
    row says `ready` in `values`, the org's slot values, for `model`, and every live
    process runs the migration. None of them with unread values."""
    if values is None:
        return set()
    marked = {t for t in targets if values.get((t, SLOT), "") == vi.READY}
    if marked:
        vectors = await index_state.slot_vectors(DOCUMENT_INDEX, org) or {}
        marked = {
            t for t in marked if (v := vectors.get((t, SLOT))) is not None and v.model == model
        }
    if not marked or not await instances.fleet_at_cached(vector_copy.SHADOW_COPY_MIGRATION):
        return set()
    return marked


def place(row: Mapping[str, Any] | None, model: str) -> copy_repo.Walk | None:
    """Where the fill of a shadow whose target's row is `row` goes on from for `model`:
    None when the row says `ready` for it, the walk's place it keeps, or the start."""
    detail = (row or {}).get("detail") or {}
    if detail.get("model") != model:
        return START
    if (row or {}).get("value") == vi.READY:
        return None
    cursor = detail.get(CURSOR)
    return (str(cursor[0]), int(cursor[1])) if cursor else START


async def fill(
    model: str,
    counted: Mapping[tuple[str, str], int],
    refused: Collection[str] | None,
    *,
    started: float,
    between_counts_s: float,
) -> Filled:
    """The pass over the shadows of `counted`, the count's namespaces that hold live chunk
    vectors of `model`, for the orgs that take work (module docstring). `started` is when
    the worker's pass began, whose budget it shares, and `between_counts_s` the time
    between two counts."""
    global _looked
    shadows = sorted(key for key in counted if naming.is_shadow(key[1]))
    shadows = [(org, ns) for org, ns in shadows if org_registry.takes_work(org, refused)]
    out = Filled()
    if not shadows:
        return out
    age_ms, live = await instances.read_below(get_client(), vector_copy.SHADOW_COPY_MIGRATION)
    # How long after a process below the migration last beat a shadow's chunk may still be
    # written with no copy row: its live window, then a writer's fleet read kept from
    # before its end (`chunk_writes.shadow_copied`).
    lag_s = instances.live_window_s() + instances.FLEET_CACHE_S
    if live or age_ms <= lag_s * 1000:
        out.waiting = True
        out.outcome["shadow.waiting"] = len(shadows)
        return out
    now = time.monotonic()
    since_s = between_counts_s if _looked is None else now - _looked
    again = age_ms <= (since_s + lag_s) * 1000
    held = {
        (str(r["org"]), str(r["namespace"])): r
        for r in await index_state.read_slots(DOCUMENT_INDEX, [SLOT])
    }
    due: dict[tuple[str, str], copy_repo.Walk] = {}
    for org, shadow in shadows:
        row = held.get((org, naming.target_of(shadow)))
        if again and row is not None and (row["value"] or CURSOR in row["detail"]):
            await _write(org, shadow, "", model=model)
            due[(org, shadow)] = START
        elif (at := place(row, model)) is not None:
            due[(org, shadow)] = at
    _looked = now
    if not due:
        return out
    width = await copy_repo.copy_width()

    def spent() -> bool:
        pass_context.check_stop()
        return time.monotonic() - started > build.PASS_BUDGET_SECONDS

    with query_tag(QUERY_TAG):
        for (org, shadow), at in due.items():
            done = await fill_one(org, shadow, model=model, width=width, after=at, spent=spent)
            out.outcome[done] += 1
            out.pending |= done != FILLED
    return out


async def fill_one(
    org: str,
    shadow: str,
    *,
    model: str,
    width: int,
    after: copy_repo.Walk,
    spent: Callable[[], bool],
) -> str:
    """Fill one shadow's copy from the walk's place `after` and re-stamp it, then mark its
    target's row `ready`; the outcome's name: `FILLED`, `PENDING` when `spent` says the
    pass's budget is used up before a statement, or `FAILED`. Each statement's start is
    recorded on the row first, unfilled, with the place it goes on from. A failure is the
    shadow's alone, and leaves it unfilled: its search scans its chunks, and the next pass
    goes on from its place."""
    target = naming.target_of(shadow)

    async def started() -> None:
        await _write(org, shadow, "", model=model, at=after, stamp=vi.FILL_STARTED_AT)

    copied = moved = 0
    try:
        # The deletes of the copy rows of chunks gone meanwhile, and of the re-stamped
        # rows, record nothing.
        with governance_journal.not_journalled("knowledge.shadow_copy"):
            while not spent():
                walk = await copy_repo.shadow_fill_upto(
                    org, shadow, model=model, width=width, after=after
                )
                if walk is None:
                    break
                rows, upto = walk
                copied += await copy_repo.fill_shadow(
                    org, shadow, model=model, width=width, after=after, upto=upto, started=started
                )
                if rows < copy_fill.FILL_ROWS:
                    break
                after = upto
            else:
                return PENDING
            while not spent():
                batch = await copy_repo.restamp_shadow(org, shadow, model=model, started=started)
                moved += batch
                if batch < copy_repo.RESTAMP_BATCH:
                    break
            else:
                return PENDING
        await _write(org, shadow, vi.READY, model=model, stamp=vi.READY_AT)
    except Exception as e:  # noqa: BLE001 — one shadow's fill must not cost the others theirs
        pass_context.note_failure(e, "shadow copy")
        log.warning(
            "shadow copy of %s/%s: not filled: %s",
            log_value(org),
            log_value(target),
            error_summary(e),
        )
        return FAILED
    if copied or moved:
        log.info(
            "shadow copy of %s/%s: %d rows copied, %d stamped",
            log_value(org),
            log_value(target),
            copied,
            moved,
        )
    return FILLED


async def unmark(*, actor: str, ch: _CHClient | None = None) -> None:
    """Mark every shadow's copy unfilled, its place dropped and its times kept: an
    embedding rebuild's publication, whose copy holds no shadow's rows. Each shadow's
    search scans its chunks until the next count fills it again."""
    for row in await index_state.read_slots(DOCUMENT_INDEX, [SLOT], ch=ch):
        if row["value"] or CURSOR in row["detail"]:
            await index_state.write_slot(
                DOCUMENT_INDEX,
                str(row["org"]),
                str(row["namespace"]),
                SLOT,
                "",
                detail="{}",
                keep=_TIMES,
                actor=actor,
                ch=ch,
            )


async def _write(
    org: str,
    shadow: str,
    value: str,
    *,
    model: str,
    at: copy_repo.Walk | None = None,
    stamp: str | None = None,
) -> None:
    """Write the shadow's target's row of it: `value`, for `model`, with the walk's place
    `at`, the times kept and the store's clock under `stamp`."""
    detail: dict[str, Any] = {"model": model}
    if at is not None:
        detail[CURSOR] = list(at)
    await index_state.write_slot(
        DOCUMENT_INDEX,
        org,
        naming.target_of(shadow),
        SLOT,
        value,
        detail=json.dumps(detail, sort_keys=True),
        keep=_TIMES,
        stamp=(stamp,) if stamp else (),
        actor=DOCUMENT_INDEX.actor,
    )
