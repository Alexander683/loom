"""The record relabel worker: under the Postgres authority, sends each record head again
once whose projection carries another label than its writer's row (docs/architecture/labels.md).

A version published before the build that labels record versions carries the defaults,
and one published before its writer's row took or lost a removal carries the label it had
then; the reads of the projection that do not check the head judge the record by them
(labels.md, "Every rewrite carries them"). The walk waits until every live process runs
`records_boot.RECORD_LABELS_MIGRATION` or later (`machines.fleet_at`; an unread fleet
waits too), since an older publisher would send a relabelled row with the defaults again,
and then until no `record.publish` job enqueued before the first pass that found the fleet
there is open, since such a job carries no label and lands with the defaults. Each pass
then reads pages of heads in (org, namespace, record id) order from the cursor of the
walk's record in `loom.mode_step_passes` (`records_boot.RELABEL_STEP`), sends again each
head whose active version differs (`records_boot.relabel_page`), and records the cursor
after each page, until too little of the pass is left for another. The heads of an org
that takes no work are skipped and the org kept in the cursor; once the round has read its
last head, each such org is walked alone once it takes work, or dropped once it is
deleting, deleted or holds no head (`records_boot.next_round`). The pass that finds no org
left marks the record passed, and from then on a pass reads nothing. A restarted pass goes
on from the recorded cursor, and a page read twice sends only a head whose row still
differs, so a page that fails in a way a retry may pass is read once more while the pass
has room. A shut cell gate holds the walk where it is.
"""

from __future__ import annotations

import logging
from collections import Counter
from datetime import datetime
from typing import Any, Final

from server.auth import machines
from server.core import ch_errors, jobs, mode_steps, org_registry
from server.core.ch import get_client, set_query_tag
from server.core.error_summary import error_summary
from server.memory.app import records_boot
from server.memory.store import pg_records, records_copy
from server.workers import pass_context
from server.workers.status import record_pass

log = logging.getLogger(__name__)

WORKER: Final = "record_relabel"
# A page starts only with this much of the pass left: a Postgres read, then two more, a
# ClickHouse read and a transaction for each namespace of its `records_copy.RELABEL_PAGE`
# heads.
# not a setting: room for one page, which the page's size bounds
_PAGE_ROOM_S: Final = 60.0

# Whether this process found the walk passed: a passed walk stays passed, so its record is
# read once a process.
_passed = False


async def run_pass() -> dict[str, Any]:
    """One pass: nothing once the walk has passed; else the walk from its recorded cursor
    (`_walk`)."""
    global _passed
    if _passed:
        pass_context.mark_idle()
        return {}
    set_query_tag(f"worker.{WORKER}")
    stored, passed_at = await mode_steps.recorded(records_boot.RELABEL_STEP)
    if passed_at is not None:
        _passed = True
        pass_context.mark_idle()
        return {}
    with record_pass(WORKER) as rec:
        rec.outcome = await _walk(stored)
    return rec.outcome


async def _walk(stored: dict[str, Any] | None) -> dict[str, Any]:
    """The walk from the cursor `stored` (None before the first pass that found every live
    process publishing record labels), once no job that predates the labels is open and
    while the cell gate is open (`_rounds`)."""
    if not await machines.fleet_at(get_client(), records_boot.RECORD_LABELS_MIGRATION):
        return {"waiting": "a live process may publish record versions without their label"}
    cursor = records_boot.RelabelCursor(**stored) if stored is not None else await _started()
    if cursor.since is not None:
        if await jobs.open_before(pg_records.KIND, datetime.fromisoformat(cursor.since)):
            return {"waiting": "a record.publish job enqueued without its label is open"}
        cursor = await _moved(cursor, cursor._replace(since=None))
    refused = await org_registry.work_refused()
    if refused is None:
        return {"waiting": "cell_gate"}
    return await _rounds(cursor, refused)


async def _started() -> records_boot.RelabelCursor:
    """The walk's first cursor, recorded: before the first head, and stamped with the
    present time on Postgres's clock, which the jobs that predate the labels are older
    than."""
    since = (await records_copy.clock()).isoformat()
    cursor = records_boot.RelabelCursor(since, list(records_copy.HEADS_START), [])
    await mode_steps.advance(records_boot.RELABEL_STEP, cursor._asdict())
    return cursor


async def _rounds(cursor: records_boot.RelabelCursor, refused: list[str]) -> dict[str, Any]:
    """The pages past `cursor` while the pass has room for one: the cursor recorded after
    each page that moved it, the next round taken once a round has read each of its heads
    (`records_boot.next_round`), and the walk marked passed once no org is left to walk.
    Counts the heads read, sent again and skipped."""
    global _passed
    done: Counter[str] = Counter()
    while pass_context.time_left() > _PAGE_ROOM_S:
        pass_context.check_stop()
        if cursor.after is None:
            following = await records_boot.next_round(cursor, refused)
            if following is None:
                await mode_steps.mark_passed(records_boot.RELABEL_STEP)
                _passed = True
                log.info("record relabel: every head read; %d sent again this pass", done["sent"])
                return {**done, "passed": 1}
            cursor = await _moved(cursor, following)
            if cursor.after is None:
                # No org left to walk takes work now: a later pass asks again.
                return {**done, "pending_orgs": len(cursor.skipped)}
            continue
        page = await _page(cursor.after, refused, cursor.org)
        done.update(heads=page.read, sent=page.sent, skipped=page.skipped)
        cursor = await _moved(cursor, cursor.past(page))
        if page.held:
            return {**done, "held": 1}
    return dict(done)


async def _moved(
    cursor: records_boot.RelabelCursor, following: records_boot.RelabelCursor
) -> records_boot.RelabelCursor:
    """`following`, recorded when it differs from `cursor`."""
    if following != cursor:
        await mode_steps.advance(records_boot.RELABEL_STEP, following._asdict())
    return following


async def _page(after: list[str], refused: list[str], only: str | None) -> records_boot.RelabelPage:
    """`records_boot.relabel_page`, read once more after a failure a retry may pass
    (`ch_errors.retry_may_pass`) while the pass has room for another page."""
    try:
        return await records_boot.relabel_page(after, refused, ch=get_client(), only=only)
    except Exception as e:  # raised again unless a retry may pass it
        if not ch_errors.retry_may_pass(e) or pass_context.time_left() <= _PAGE_ROOM_S:
            raise
        log.warning("record relabel: a page failed, read once more: %s", error_summary(e))
    return await records_boot.relabel_page(after, refused, ch=get_client(), only=only)
