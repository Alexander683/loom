"""The record relabel worker: under the Postgres authority, sends each record head again
once whose projection carries another label than its writer's row (docs/architecture/labels.md).

A version published before the build that labels record versions carries the defaults,
and one published before its writer's row took or lost a removal carries the label it had
then; the reads of the projection that do not check the head judge the record by them
(labels.md, "Every rewrite carries them"). The walk waits until every live process runs
`records_boot.RECORD_LABELS_MIGRATION` or later (`machines.fleet_at`; an unread fleet
waits too), since an older publisher would send a relabelled row with the defaults again.
Each pass then reads pages of heads in (org, namespace, record id) order from the cursor
of the walk's record in `loom.mode_step_passes` (`records_boot.RELABEL_STEP`), sends again
each head whose active version differs (`records_boot.relabel_page`), and records the
cursor after each page, until too little of the pass is left for another. The page that
finds no head past the cursor marks the record passed, and from then on a pass reads
nothing. A restarted pass goes on from the recorded cursor, and a page read twice sends
only a head whose row still differs, so a page that fails in a way a retry may pass is
read once more while the pass has room. The heads of an org that takes no work are
skipped, and a shut cell gate holds the walk where it is.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Final

from server.auth import machines
from server.core import ch_errors, mode_steps, org_registry
from server.core.ch import get_client, set_query_tag
from server.core.error_summary import error_summary
from server.memory.app import records_boot
from server.memory.store import records_copy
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
    """One pass: nothing once the walk has passed; else the walk's pages from its recorded
    cursor (`_walk`)."""
    global _passed
    if _passed:
        pass_context.mark_idle()
        return {}
    set_query_tag(f"worker.{WORKER}")
    cursor, _passed = await mode_steps.recorded(records_boot.RELABEL_STEP)
    if _passed:
        pass_context.mark_idle()
        return {}
    with record_pass(WORKER) as rec:
        rec.outcome = await _walk(list(cursor or records_copy.HEADS_START))
    return rec.outcome


async def _walk(after: list[str]) -> dict[str, Any]:
    """The pages past `after` while the pass has room for one, once every live process
    publishes record labels and while the cell gate is open: the cursor recorded after
    each page that moved it, and the walk marked passed by the page that finds no head.
    Counts the heads read, sent again and skipped."""
    global _passed
    if not await machines.fleet_at(get_client(), records_boot.RECORD_LABELS_MIGRATION):
        return {"waiting": "a live process may publish record versions without their label"}
    refused = await org_registry.work_refused()
    if refused is None:
        return {"waiting": "cell_gate"}
    done: Counter[str] = Counter()
    while pass_context.time_left() > _PAGE_ROOM_S:
        pass_context.check_stop()
        page = await _page(after, refused)
        done.update(heads=page.read, sent=page.sent, skipped=page.skipped)
        if page.last is None:
            await mode_steps.mark_passed(records_boot.RELABEL_STEP)
            _passed = True
            log.info("record relabel: every head read; %d sent again this pass", done["sent"])
            return {**done, "passed": 1}
        if page.last != after:
            await mode_steps.advance(records_boot.RELABEL_STEP, page.last)
            after = page.last
        if page.held:
            return {**done, "held": 1}
    return dict(done)


async def _page(after: list[str], refused: list[str]) -> records_boot.RelabelPage:
    """`records_boot.relabel_page`, read once more after a failure a retry may pass
    (`ch_errors.retry_may_pass`) while the pass has room for another page."""
    try:
        return await records_boot.relabel_page(after, refused, ch=get_client())
    except Exception as e:  # raised again unless a retry may pass it
        if not ch_errors.retry_may_pass(e) or pass_context.time_left() <= _PAGE_ROOM_S:
            raise
        log.warning("record relabel: a page failed, read once more: %s", error_summary(e))
    return await records_boot.relabel_page(after, refused, ch=get_client())
