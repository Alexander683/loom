"""Which sources mine decisions from their documents, and when a document is mined
(docs/features/knowledge.md#mining-decisions). Pure: no I/O.

A source mines when it is eligible and its switch is on. Eligible: an active source whose
documents are stored in its namespace and shown to every reader of it, native
(`sources.served`) or assigned to a worker subject (a mapped, table or push source
included). A mirrored copy is shown only to the readers its list admits and a decision
row to every reader of the namespace, so no mirrored source mines. A native source's
switch is its row's `mine_decisions`; an assigned source's is `mine_decisions` in its
controls row's mining options, since every assignment rewrites its registration row's
options: absent reads off. A rolling source mines only once an admin turned mining on for
it (`mining_enabled_at`): its decisions, confirmed or not, purge with its window, so a
stored switch alone never mines one.

The `decision_mining` worker mines a source's documents newest said time first. A thread
(a chat, an issue or an email thread) waits the source's quiet period after its last
message, so a conversation still going is mined once it settles; a machine-authored
document is never mined.

A source's mining options narrow what it mines (`not_mined_for`): a selection names the
containers mined by field, a chat source's channels and a tracker's or a code host's
projects and labels as its documents name them, and exclusion rules keep out a document
holding one of a facet's values. Each source also spends within a daily budget; a
document left waiting for it is queued, never dropped.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from typing import Any, Final

from server.core.ifc import machine_authored as machine_author
from server.knowledge.domain import rolling, slack
from server.knowledge.domain.kinds import github, linear
from server.knowledge.domain.recording_copies import SUMMARY_FORMAT
from server.knowledge.domain.source_controls import MiningOptions, mining_switch
from server.knowledge.domain.sources import (
    CHAT_KIND,
    NAMESPACE_ACCESS,
    KnowledgeSource,
    is_assigned,
    served,
)
from server.memory.domain import lineage

# The migration that creates loom.decision_mining: the worker mines, and an update writes
# an assigned source's switch, only once every live process runs it, since an older one
# mines in its sync pass and its controls write drops the mining options
# (schemas/migrations/468_decision_mining.sql).
DECISION_MINING_MIGRATION: Final = 468
# The migration that creates loom.decision_mining_spend: an update writes a source's
# mining options only once every live process runs it, since an older one mines with no
# budget or selection (schemas/migrations/469_decision_mining_spend.sql).
MINING_SPEND_MIGRATION: Final = 469
# The origins whose documents are threads that wait the quiet period.
THREAD_ORIGINS: Final = frozenset({"chat", "email", "issue"})
# The `ingested_format` of a document the store wrote from another one: a meeting's
# summary is a machine-written account of a transcript that is mined itself.
MACHINE_FORMATS: Final = frozenset({SUMMARY_FORMAT})
NOT_SHOWN_TO_ALL: Final = (
    "Decisions are mined only from a source shown to every reader of its namespace."
)
# A document that waits at its revision (its chunks are not searchable yet, or its
# channel's notice is pending) is chosen again after a wait that doubles from the first
# to the last.
FIRST_WAIT_S: Final = 60  # not a setting: an embedding lag is seconds to minutes
LAST_WAIT_S: Final = 1800  # not a setting: a backfill lag may take hours


# Why a row waits in state `queued`: its source spent its daily budget, or the budget is 0.
QUEUED_SPENT: Final = "budget"
QUEUED_PAUSED: Final = "paused"
# Why a rolling source's row waits: its copy's decisions could come due before the pass
# that would mine it ends, so it waits for the copy to be derived again or removed.
ROLLING_WINDOW: Final = "window"
# Why a row is skipped by its source's mining options.
NOT_SELECTED: Final = "not_selected"
EXCLUDED: Final = "excluded"
# The container fields a selection names, each with the native kinds whose documents name
# its containers and how: a chat document by the channel id its address holds (''), a
# tracker's or a code host's by its kind tags of that prefix (a project's name, a
# repository's owner/name, a label's name).
SELECT_FIELDS: Final[Mapping[str, Mapping[str, str]]] = {
    "channels": {CHAT_KIND: ""},
    "projects": {"linear": linear.PROJECT_TAG, "github": github.REPOSITORY_TAG},
    "labels": {"linear": linear.LABEL_TAG, "github": github.LABEL_TAG},
}


def refusal(src: KnowledgeSource) -> str:
    """Why `src`'s documents are never mined, as an update that turns mining on is refused;
    '' when they may be. Judged on the source's kind and access, whatever its switch."""
    if served(src) or (is_assigned(src) and src.access == NAMESPACE_ACCESS):
        return ""
    return NOT_SHOWN_TO_ALL


def eligible(src: KnowledgeSource) -> bool:
    """Whether `src` may mine: an active source `refusal` does not refuse."""
    return src.active and not refusal(src)


def switch_of(src: KnowledgeSource, mining_json: str) -> bool:
    """Whether mining is turned on for `src`: a native source's row option, an assigned
    source's controls option (`mining_json`, as stored; off when absent or unreadable).
    Off for any other source."""
    if served(src):
        return src.mine_decisions
    if is_assigned(src):
        return mining_switch(mining_json)
    return False


def turned_on(src: KnowledgeSource, mining_json: str) -> bool:
    """Whether mining is on for `src`: its switch (`switch_of`), and for a rolling source
    only once an admin turned mining on for it (`mining_enabled_at`). A rolling source's
    switch stored on without that time (an older add's default, or one its origin gave
    it while its terms were attested) mines nothing."""
    if not switch_of(src, mining_json):
        return False
    return rolling.rolling_of(src) is None or bool(src.mining_enabled_at)


def mines(src: KnowledgeSource, mining_json: str = "") -> bool:
    """Whether the mining worker mines `src`'s documents: eligible and turned on
    (`turned_on`). `mining_json` is the source's stored mining options, which only an
    assigned source reads."""
    return eligible(src) and turned_on(src, mining_json)


def origin_of_doc(md: Mapping[str, Any]) -> str:
    """Where a document's words were said (`lineage.origin_of`, every origin told apart):
    `meeting`, `chat`, `email`, `issue` or `document`."""
    return lineage.origin_of(md, widened=True)


def ripe_at(said_at: datetime, origin: str, quiet_s: int) -> datetime:
    """When a document said at `said_at` may be mined: a thread once `quiet_s` passed
    since its last message, anything else at once."""
    return said_at + timedelta(seconds=quiet_s) if origin in THREAD_ORIGINS else said_at


def machine_authored(meta: Mapping[str, Any]) -> bool:
    """Whether a document's text was written by a machine: its author kind is a bot's or
    an agent's, or it is a summary the store wrote from another document
    (`MACHINE_FORMATS`), which `lineage.item_type_of` reads as an ordinary document."""
    return machine_author(str(meta.get("author_kind") or "")) or (
        meta.get("ingested_format") in MACHINE_FORMATS
    )


def mined_revision(head: Mapping[str, Any]) -> str:
    """The revision a document is mined at: its source revision, with the hash of its text
    when its metadata records one (`text_sha256`: a page store's page and a folder's
    native document), since such a copy can be written again at the same revision with
    other text."""
    text = str(head.get("text_sha256") or "")
    revision = str(head.get("source_revision") or "")
    return f"{revision}@{text}" if text else revision


def said_at_of(
    meta: Mapping[str, Any], last_said: datetime | None, written_at: datetime
) -> datetime:
    """When a document was last said: its last message's time (`last_said`, from its
    turn map), else its item time, else its creation time, else `written_at`."""
    if last_said is not None:
        return last_said
    created = lineage.item_time_of({"source_modified_at": meta.get("source_created_at")})
    return lineage.item_time_of(meta) or created or written_at


def wait_s(waits: int) -> int:
    """The wait before a document that already waited `waits` times at its revision is
    chosen again."""
    return min(FIRST_WAIT_S << min(waits, 16), LAST_WAIT_S)


def select_fields(src: KnowledgeSource) -> frozenset[str]:
    """The fields a selection of `src`'s documents may name: those its kind's documents
    carry, for a native source; none for another, whose documents a worker writes."""
    if not served(src):
        return frozenset()
    return frozenset(f for f, kinds in SELECT_FIELDS.items() if src.kind in kinds)


def containers(field: str, kind: str, uri: str, tags: Iterable[str]) -> frozenset[str]:
    """The containers of `field` a document of a `kind` source at `uri` with `tags` names;
    none for a field the kind does not carry."""
    prefix = SELECT_FIELDS.get(field, {}).get(kind)
    if prefix is None:
        return frozenset()
    if not prefix:
        return frozenset({slack.channel_of(uri)} - {""})
    return frozenset(t[len(prefix) :] for t in tags if t.startswith(prefix))


def not_mined_for(
    options: MiningOptions,
    kind: str,
    uri: str,
    tags: Iterable[str],
    facets: Mapping[str, Sequence[str]],
) -> str:
    """Why `options` keep a document of a `kind` source from being mined: NOT_SELECTED when
    a field the selection names lists none of the containers the document names (each
    field named must match), EXCLUDED when it holds a value an exclusion rule lists for
    its facet (`facets`: the document's values by facet); '' when it is mined."""
    kept = list(tags)
    for name, wanted in options.select.items():
        if not wanted & containers(name, kind, uri, kept):
            return NOT_SELECTED
    for facet, values in options.exclude:
        if values.intersection(facets.get(facet, ())):
            return EXCLUDED
    return ""
