"""An access mirror's access sets as its writes keep them: the set id each copy row of a
mirror carries, the set rows a write needs before its copy rows, the move of a
document's copy rows when its list changes and its text does not, and each sync turn's
upkeep (`server/core/vectors/index/access_sets.py`, the read they serve).

Under the Postgres authority a writer still stamps each copy row's set, a hash of its
list's keys that holds no personal data, and writes no set row: a mirror search there
reads the whole mirror, since its access lists live in Postgres. Neither the re-stamp
nor the upkeep runs there.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from server.core import governance_journal, pg
from server.core.ch import query_tag
from server.core.error_summary import error_summary
from server.core.logging_config import log_value
from server.core.naming import is_mirror_name
from server.core.vectors.index.access_sets import copy_set_id
from server.embedding import get_embedder
from server.knowledge.domain import access_list
from server.knowledge.store import access_sets as store

if TYPE_CHECKING:
    from server.knowledge.app.document_effects import WriteContext

log = logging.getLogger(__name__)

# A copy row's document: (org, namespace, source_uri).
Address = tuple[str, str, str]


def keys_of(access_json: str) -> list[str]:
    """The access keys a document stored with `access_json` holds (`access_list.access_keys`,
    the twin of `loom.documents.access_keys`)."""
    return access_list.access_keys(access_list.from_json(access_json))


def address(row: Mapping[str, Any]) -> Address:
    """The document a chunk row or a document row is of."""
    return str(row["org"]), str(row["namespace"]), str(row["source_uri"])


def copy_sets(
    rows: Iterable[Mapping[str, Any]], lists: Mapping[Address, str]
) -> dict[Address, tuple[int, list[str]]]:
    """The set id and the keys of each mirror document of `rows`, by address, from the
    access list `lists` gives it (its row's `access_json`). A document `lists` does not
    name takes set 0, which a sync turn's audit stamps later (`upkeep`)."""
    out: dict[Address, tuple[int, list[str]]] = {}
    for r in rows:
        at = address(r)
        if at in out or at not in lists or not is_mirror_name(at[1]):
            continue
        keys = keys_of(lists[at])
        out[at] = (copy_set_id(at[1], keys=keys), keys)
    return out


async def ensure(sets: Mapping[Address, tuple[int, list[str]]]) -> None:
    """The set rows a chunk batch's copy rows (`copy_sets`) name, before they are written;
    none under the Postgres authority."""
    if pg.enabled():
        return
    grouped: dict[tuple[str, str], dict[int, list[str]]] = {}
    for (org, namespace, _uri), (set_id, keys) in sets.items():
        if set_id:
            grouped.setdefault((org, namespace), {})[set_id] = keys
    for (org, namespace), wanted in sorted(grouped.items()):
        await store.ensure(org, namespace, wanted)


async def after_lists(ctxs: Sequence[WriteContext]) -> None:
    """The copy rows of each stored mirror document whose access keys changed while its
    text did not moved to its new set: the write kept its chunks, and their copy rows.
    A failure leaves them in their old set, which the next turn's audit repairs."""
    if pg.enabled():
        return
    moves: dict[tuple[str, str, int], tuple[set[int], list[str], list[str]]] = {}
    for ctx in ctxs:
        row, prior = ctx.row, ctx.prior
        if row is None or prior is None or not is_mirror_name(ctx.namespace):
            continue
        if row.content_sha256 != prior.content_sha256 or row.access_json == prior.access_json:
            continue
        new_keys, old_keys = keys_of(row.access_json), keys_of(prior.access_json)
        new = copy_set_id(ctx.namespace, keys=new_keys)
        old = copy_set_id(ctx.namespace, keys=old_keys)
        if new == old:
            continue
        # Rows no writer stamped are in set 0, beside those of the prior list's set.
        olds, _, uris = moves.setdefault((ctx.org, ctx.namespace, new), ({0}, new_keys, []))
        olds.add(old)
        uris.append(ctx.source_uri)
    for (org, namespace, new), (olds, keys, uris) in sorted(moves.items()):
        try:
            # Housekeeping (no record): each moved row is written under its new set first.
            with (
                query_tag("knowledge.mirror.restamp"),
                governance_journal.not_journalled("knowledge.mirror_access_sets"),
            ):
                await store.ensure(org, namespace, {new: keys})
                await store.restamp(org, namespace, sorted(olds), new, uris)
        except Exception as e:  # noqa: BLE001 — a stored list must not fail on its copy's set; the audit moves it
            log.warning(
                "mirror access sets: %s kept its old sets: %s",
                log_value(namespace),
                error_summary(e),
            )


async def upkeep(org: str, mirror: str) -> None:
    """A sync turn's upkeep of `mirror`'s sets: the audit moves the copy rows whose set is
    not their document's (a lost re-stamp, a row a writer left in set 0), then each set
    is counted again. Never raises: the turn's own answer stands."""
    if pg.enabled() or not mirror:
        return
    try:
        # Housekeeping (no record): a moved row is written under its new set first, and
        # an orphaned set holds no copy row.
        with (
            query_tag("knowledge.mirror.access_sets"),
            governance_journal.not_journalled("knowledge.mirror_access_sets"),
        ):
            await _repair(org, mirror)
            await store.refresh(org, mirror, model=get_embedder().model_name)
    except Exception as e:  # noqa: BLE001 — a turn must not fail on its mirror's upkeep; the next turn runs it again
        log.warning("mirror access sets: %s not kept: %s", log_value(mirror), error_summary(e))


async def _repair(org: str, mirror: str) -> None:
    """The copy rows `store.stamp_drift` finds moved to their documents' sets, one
    re-stamp for each pair of sets."""
    moves: dict[tuple[int, int], list[str]] = {}
    keys: dict[int, list[str]] = {}
    for r in await store.stamp_drift(org, mirror):
        held, want = int(r["held"]), int(r["want"])
        moves.setdefault((held, want), []).append(str(r["source_uri"]))
        keys[want] = list(r["keys"])
    if not moves:
        return
    await store.ensure(org, mirror, {s: k for s, k in keys.items() if s})
    for (held, want), uris in sorted(moves.items()):
        await store.restamp(org, mirror, [held], want, uris)
