"""The access sets of an access mirror, and the key ranges of its coded copy a reader's
search reads (docs/architecture/vector-index-methods.md, "Access mirrors").

An access set is one distinct access list among a mirror's documents, named by the set
id of its access keys (`access_set_id`, the one set id of `server/core/set_ids.py`). A
mirror's copy rows (`loom.chunk_ivf`) carry their document's set id in `set_id`, the
column after the model in the copy's sort key, so the sets a reader may hold are key
ranges of the copy, read codes first. `loom.vector_access_sets` holds each set's keys and
its copy rows, one row a set of a mirror; set 0 is the set with no key, which also holds
the rows no writer stamped (a build before this one's, or a copy written before its
document's list was known).

A set is a reader's when its keys hold one of the reader's candidate keys, the bucket
keys (`owner`, `group`, `email_unicode`, `domain_unicode`) included, so the ranges hold
every row the reader's coarse keys admit; set 0 is every reader's. The ranges only prune:
the per-row access check decides what is served. Past `MAX_SET_RANGES` sets, or past
`vector_access_set_fallback_share` of the mirror's granules, the ranges read about as
much as the whole copy, so the search reads the whole mirror with the per-row check
(`SetRanges.fallback`). So does a mirror with no set row and a cut that cannot be read:
the whole mirror is always a correct read.

A derived shadow's copy rows carry their chunk's label set in the same column
(`vi.copy_set_id`), so a search reads the label sets a reader may read there, which the
request's label scope already holds, as key ranges too (`shadow_ranges`), set 0 among
them, and the whole shadow past `MAX_SET_RANGES` sets.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import ceil
from typing import Final

from server.core import set_ids
from server.core.ch import decision_settings, query_tag
from server.core.error_summary import error_summary
from server.core.repo_base import _CHClient, _default_client
from server.settings import settings

log = logging.getLogger(__name__)

# The set id of a set of access keys: the one of `server/core/set_ids.py`, so the id a copy
# row stores has one implementation in Python and one in ClickHouse.
access_set_id = set_ids.set_id
access_set_id_sql = set_ids.set_id_sql

TABLE: Final = "loom.vector_access_sets"
# not a setting: past this many sets a reader's ranges are no narrower read than the
# whole mirror, and their parameter grows past what a statement should bind
MAX_SET_RANGES: Final = 1024
# The coded copy's index granularity (`loom.chunk_ivf`): the rows one key range reads at
# least.
GRANULE_ROWS: Final = 256

# The sets of each mirror whose keys meet the reader's, with their rows; the rows of set
# 0; and every set's rows. The match is an `-If` combinator, so it runs after FINAL has
# collapsed each set's versions, never on an older version of a set. One more set than
# MAX_SET_RANGES tells a reader past it.
_READER_SETS: Final = (
    "SELECT namespace, "
    f"groupArrayIf({MAX_SET_RANGES + 1})((set_id, rows), "
    "set_id != 0 AND hasAny(keys, {keys:Array(String)})) AS sets, "
    "sumIf(rows, set_id = 0) AS unstamped, sum(rows) AS total "
    f"FROM {TABLE} FINAL "
    "WHERE org = {org:String} AND namespace IN {nss:Array(String)} "
    "GROUP BY namespace"
)


@dataclass(frozen=True)
class SetRanges:
    """The key ranges of one mirror's copy a reader's search reads."""

    # The reader's set ids, set 0 first: the rows no writer stamped are every reader's.
    set_ids: tuple[int, ...]
    # The share of the mirror's granules the ranges read.
    granule_share: float
    # The ranges read about as much as the whole mirror: read it whole, with the
    # per-row check.
    fallback: bool


# A mirror with no set row: the whole mirror is read.
WHOLE: Final = SetRanges(set_ids=(0,), granule_share=1.0, fallback=True)


def granule_share(
    set_rows: Iterable[int], total_rows: int, granule_rows: int = GRANULE_ROWS
) -> float:
    """The share of a mirror's granules the ranges of sets of `set_rows` rows read, of
    its `total_rows`, at most 1: each range one granule more than its rows fill, since
    it can begin inside one."""
    total = max(1, ceil(total_rows / granule_rows))
    return min(1.0, sum(ceil(r / granule_rows) + 1 for r in set_rows) / total)


def fallback_share() -> float | None:
    """`vector_access_set_fallback_share`, None when it cannot be read: the caller then
    reads the whole mirror."""
    try:
        return float(settings.vector_access_set_fallback_share)
    except Exception as e:  # noqa: BLE001 — an unread cut reads the whole mirror, never fails the search
        log.warning("access sets: the fallback share is unread: %s", error_summary(e))
        return None


def set_ranges(
    sets: Sequence[tuple[int, int]], unstamped: int, total: int, *, cut: float | None
) -> SetRanges:
    """A reader's ranges of one mirror from its matched `sets` ((set id, rows) each), the
    rows of set 0 (`unstamped`) and the mirror's rows (`total`): the whole mirror past
    `MAX_SET_RANGES` sets, past `cut` of its granules, or with no cut."""
    share = granule_share((unstamped, *(rows for _, rows in sets)), total)
    fallback = cut is None or len(sets) > MAX_SET_RANGES or share > cut
    return SetRanges((0, *(int(s) for s, _ in sets)), share, fallback)


async def reader_sets(
    org: str,
    namespaces: Sequence[str],
    reach_keys: Sequence[str],
    *,
    ch: _CHClient | None = None,
) -> dict[str, SetRanges]:
    """The ranges of each mirror of `namespaces` a reader whose candidate keys are
    `reach_keys` reads, from one statement for every mirror; `WHOLE` for a mirror with no
    set row. A decision statement: a cached condition over an older set list would leave
    readable rows out."""
    if not namespaces:
        return {}
    cut = fallback_share()
    with query_tag("knowledge.mirror.reader_sets"):
        rows = await (ch or _default_client()).query_all(
            _READER_SETS,
            params={"org": org, "nss": sorted(set(namespaces)), "keys": sorted(set(reach_keys))},
            settings=decision_settings(),
        )
    found: dict[str, SetRanges] = {ns: WHOLE for ns in namespaces}
    for r in rows:
        found[str(r["namespace"])] = set_ranges(
            [(int(s), int(n)) for s, n in r["sets"]],
            int(r["unstamped"]),
            int(r["total"]),
            cut=cut,
        )
    return found


def range_pairs(ranges: Mapping[str, SetRanges]) -> list[tuple[str, int]]:
    """The (mirror, set id) key ranges of the mirrors whose ranges are read, for a
    statement's typed tuple parameter."""
    return [(ns, s) for ns, r in sorted(ranges.items()) if not r.fallback for s in r.set_ids]


def shadow_ranges(
    sets: Mapping[str, Sequence[int]], shadows: Iterable[str], *, capped: Collection[str] = ()
) -> tuple[list[tuple[str, int]], list[str]]:
    """The (shadow, set id) key ranges of the coded copy a read of `shadows` reads, by the
    label sets the reader may read in each (`LabelScope.shadows`): set 0, the rows no
    writer stamped, and each set; and the shadows read whole, those past `MAX_SET_RANGES`
    sets and those whose sets the loader could not read whole (`capped`), whose rows the
    read's label condition alone decides. A shadow with no readable set is never read,
    so it is in neither. The ranges only prune: the label condition decides."""
    pairs: list[tuple[str, int]] = []
    whole: list[str] = []
    for shadow in sorted(set(shadows)):
        ids = sets.get(shadow, ())
        if shadow in capped or len(ids) > MAX_SET_RANGES:
            whole.append(shadow)
        elif ids:
            pairs += [(shadow, s) for s in (0, *sorted({int(i) for i in ids}))]
    return pairs, whole
