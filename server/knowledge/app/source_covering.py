"""Covering: a person's connected source stores no item that an active central source of
the same upstream tenant holds while that central copy admits the person, and an add of
a tenant already registered warns (docs/architecture/document-sources.md, "Covered
items and duplicate registrations").

A source's tenant (`tenant_key`) is `<kind>:<tenant id>`: the tenant its upstream reports
to the credential (a page store's workspace, a tracker's organization, a chat workspace's
team), never the credential's subject, so two credentials of one tenant name one tenant.
A source holding its own credential asks its upstream once and keeps the answer in its
options (`shared_tenant`). A connected source keeps its tenant in its own sync state: a
page store's is the workspace its owner's connection was granted in, read from the
connection; a tracker's is the organization its team turn keeps, else asked of the
upstream with the token its turn already holds (`prefetch`) once the org registers a
central source of its kind, so covering never refreshes a connection. A kind that
reports no tenant has none, and nothing covers or warns for it.

A connected source's turn binds a `Cover` (`cover_for`, `bound`). Before an item is
fetched, `sync_item` asks it whether a central copy covers the item: a central source of
the tenant, holding its own credential, holds a live copy at the item's address, and its
permission check admits the source's owner as the pass reads it, with no request auth
(the owner is not calling). A collection-wide copy admits an owner whose own grants give
them at least viewer on its namespace (`sharing.person_role`); a per-item copy admits an
owner whom its list names by a spelling the directory ties to them (`aliases.aliases_of`)
while its source's listing is within the permission bound; an observed copy admits an
owner its presenter set names while the owner's own presenter row on its source is
presenting with a complete listing within that bound. A group, a domain or a link share
admits no owner here, so such an item stays the owner's own. A read that fails
covers nothing that pass: the owner keeps their copy. A covered item is not fetched, its
stored copy is retired, and the turn counts it; the check runs again every pass, so an
item the central copy retires or stops admitting the owner to is stored at the next one.
A turn that knows its listing decides its addresses a page at a time (`prefetch`), in as
few statements as a parameter carries for every central copy together; an address it did
not name is decided alone.

An observed source's listing pass builds a cover too (`cover_for`) and hands it to
`observed_listing.run_pass`, binding none, so a sync step that reads `current` counts no
item twice: a collection-wide source of its tenant in its own collection covers its items
for every presenter, since each of them reads that collection, so the pass stores no copy
of an item that source holds and retires one stored before.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

from server.auth import aliases, authz, sharing
from server.clients import linear, notion
from server.clients._checked_access import Credential
from server.core import ch_params
from server.core.ch import decision_reads, sequential_reads
from server.core.diagnostics import private_work
from server.core.logging_config import log_value
from server.knowledge.api.models_sources import (
    ALREADY_REGISTERED,
    KnowledgeSourceRegistration,
    KnowledgeSourceWarning,
    hidden_words,
)
from server.knowledge.app import source_access
from server.knowledge.domain import access_list, observed
from server.knowledge.domain.connected_accounts import source_matches
from server.knowledge.domain.document_access import fresh
from server.knowledge.domain.kinds import linear as linear_kind
from server.knowledge.domain.sources import (
    MIRRORED_ACCESS,
    NAMESPACE_ACCESS,
    TENANT_KEY,
    KnowledgeSource,
    copy_tag,
    is_observed,
    is_worker_source,
    mirror_synced,
    mirror_uri_suffix,
    stored_uri,
)
from server.knowledge.store import connected_accounts as account_store
from server.knowledge.store import mirrors as mirrors_repo
from server.knowledge.store import presenters as presenter_store
from server.knowledge.store import source_access as access_store
from server.knowledge.store import sources as source_store
from server.operations.base import Role
from server.settings import settings

log = logging.getLogger("loom.knowledge.source_covering")

# The kinds whose upstream reports a tenant: a chat source's in its config, the others
# asked of the upstream with the source's credential.
TENANT_KINDS = frozenset({"notion", "linear", "slack"})
# Addresses one covering decision asks about together.
PAGE = 500  # not a setting: a bound on one decision's reads
# The sync-state key of the items a connected turn left to a central copy: replaced each
# turn, as `knowledge.source.inspect` shows it.
COVERED_KEY = "covered"
# The sync-state key of a connected source's tenant, once known.
TENANT_STATE = TENANT_KEY
_CURRENT: ContextVar[Cover | None] = ContextVar("source_cover", default=None)


async def tenant_id(kind: str, credential: Credential, config: dict[str, Any]) -> str:
    """The tenant the upstream reports to `credential`: a chat source's team from its
    `config`, a page store's workspace, a tracker's organization; '' for a kind that
    reports none. An upstream refusal raises."""
    if kind == "slack":
        return str(config.get("team_id") or "")
    if kind == "notion":
        return await notion.workspace_id(credential)
    if kind == "linear":
        return await linear.organization_id(credential)
    return ""


def key_of(kind: str, tenant: str) -> str:
    """The tenant key of `tenant`, a tenant id of `kind`; '' for no tenant. A page store's
    workspace id is spelled without dashes and in lower case, as each of its answers may
    spell it either way."""
    if kind == "notion":
        tenant = tenant.replace("-", "").lower()
    return f"{kind}:{tenant}" if tenant else ""


async def shared_tenant(src: KnowledgeSource, *, deadline: float) -> str:
    """The tenant key of `src`, a source holding its own credential: the one its options
    keep, else its kind's answer for its credential, opened by `deadline` (monotonic); ''
    for any other source and a kind that reports none. Called inside the draw scope of the
    caller's turn. An upstream refusal raises."""
    if src.tenant_key or src.kind not in TENANT_KINDS or src.credential_mode != "shared":
        return src.tenant_key
    credential: Credential = ""
    if src.kind != "slack":
        from server.knowledge.app import sources as source_ops  # it imports this module

        credential = await source_ops.credential_for(src, deadline=deadline)
    return key_of(src.kind, await tenant_id(src.kind, credential, src.config))


async def connected_tenant(src: KnowledgeSource, detail: dict[str, Any]) -> str:
    """The tenant key of `src`, a connected source, as far as it is known before its turn
    asks the upstream: the one its sync-state `detail` keeps, else a tracker's
    organization its team turn keeps there, else a page store's workspace its owner's
    connection was granted in; '' otherwise. A failed read raises."""
    kept = detail.get(TENANT_STATE)
    if isinstance(kept, str) and kept:
        return kept
    if src.kind == "linear":
        organization = detail.get(linear_kind.ORG_STATE)
        return key_of(src.kind, organization) if isinstance(organization, str) else ""
    if src.kind != "notion":
        return ""
    account = await account_store.get(src.org, src.owner_subject, src.kind)
    if account is None or not source_matches(
        account,
        org=src.org,
        owner=src.owner_subject,
        kind=src.kind,
        connection_id=src.connection_id,
    ):
        return ""
    return key_of(src.kind, account.workspace_id)


def central(src: KnowledgeSource) -> bool:
    """Whether `src` is a central copy of its tenant: a source holding its own credential
    whose copies are read collection-wide in its namespace, or per item in the namespace's
    mirror where the sync writes them."""
    if src.credential_mode != "shared" or is_worker_source(src):
        return False
    return src.access == NAMESPACE_ACCESS or mirror_synced(src)


async def registrations_of(org: str, tenant: str) -> list[KnowledgeSource]:
    """The org's active central registrations of `tenant` (`central`), by namespace and
    name: one statement over the org's source rows."""
    if not tenant:
        return []
    found = await source_store.active_sources_of(org)
    return [s for s in found if s.tenant_key == tenant and central(s)]


async def warning_for(
    org: str, tenant: str, *, source_id: str = ""
) -> KnowledgeSourceWarning | None:
    """The `already_registered` warning of an add of `tenant`, None when no other active
    registration holds it: each registration in a namespace the caller reads by its
    namespace and name, the others only counted."""
    others = [s for s in await registrations_of(org, tenant) if s.source_id != source_id]
    if not others:
        return None
    readable = set(
        await authz.readable_among(
            org, [s.namespace for s in others], unverified="source_registrations_unverified"
        )
    )
    named = [s for s in others if s.namespace in readable]
    hidden = len(others) - len(named)
    words = [f"{s.namespace}/{s.name}" for s in named] + ([hidden_words(hidden)] if hidden else [])
    return KnowledgeSourceWarning(
        code=ALREADY_REGISTERED,
        message=f"this upstream is already registered as {', '.join(words)}; the source is "
        "added all the same, and duplicate_reason records why both are kept",
        registrations=[
            KnowledgeSourceRegistration(namespace=s.namespace, name=s.name) for s in named
        ],
        hidden=hidden,
    )


@dataclass(frozen=True, slots=True)
class _Central:
    """A central source whose copies the cover reads: where they live and, for a per-item
    one, that its list decides each item; for an observed one, the spellings its presenter
    sets name the owner by."""

    src: KnowledgeSource
    home: str
    per_item: bool
    presenter_spellings: tuple[str, ...] = ()


class Cover:
    """The covering decisions of one connected turn or one observed listing pass: each
    copy address of its source, bound by its `mirror_uri`, covered or not, and how many
    items it skipped. Its tenant's central copies are read once, at its first decision
    (`_load`); `tenant` is '' until known."""

    def __init__(self, src: KnowledgeSource, tenant: str) -> None:
        self.src = src
        self.tenant = tenant
        self._centrals: list[_Central] | None = None
        self._spellings: frozenset[str] = frozenset()
        self._suffix = mirror_uri_suffix(src.source_id)
        self._decided: dict[str, bool] = {}
        # The (home, set id) of the observed central sets the page being decided names
        # that name the owner (`_named_sets`).
        self._named: set[tuple[str, str]] = set()
        self.covered = 0

    async def prefetch(self, uris: Iterable[str], *, credential: Credential = "") -> None:
        """Decide the undecided copy addresses of `uris`, a page at a time; `credential`,
        the token the turn holds, asks the upstream for a tenant not yet known."""
        await self._load(credential)
        if not self._centrals:
            return
        todo = [u for u in dict.fromkeys(uris) if u not in self._decided]
        for page in itertools.batched(todo, PAGE):
            await self._decide(page)

    async def covers(self, uri: str) -> bool:
        """Whether a central copy covers the item at the copy address `uri`; counted."""
        await self._load("")
        if not self._centrals:
            return False
        if uri not in self._decided:
            await self._decide((uri,))
        hit = self._decided[uri]
        self.covered += hit
        return hit

    async def _load(self, credential: Credential) -> None:
        """Read once which central copies may cover for the owner, as the pass reads the
        owner's standing now (`_centrals_for`). The upstream is asked for a tenant not yet
        known only when the org registers a central source of the kind at all; none cover
        for a tenant still unknown, and none when the tenant or the registrations do not
        read."""
        if self._centrals is not None:
            return
        self._centrals = []
        kind = self.src.kind
        try:
            found = [
                s
                for s in await source_store.active_sources_of(self.src.org)
                if s.kind == kind and central(s)
            ]
            if found and not self.tenant and credential:
                self.tenant = key_of(kind, await tenant_id(kind, credential, self.src.config))
            found = [s for s in found if self.tenant and s.tenant_key == self.tenant]
        except Exception as e:  # noqa: BLE001 — an unread tenant covers nothing this pass
            log.warning(
                "source %s: tenant unread, nothing covered: %s",
                log_value(self.src.source_id),
                type(e).__name__,
            )
            return
        if found:
            self._centrals, self._spellings = await _centrals_for(self.src, found)

    async def _decide(self, uris: tuple[str, ...]) -> None:
        """Decide `uris` against every central copy `_load` kept, in as few statements as a
        parameter carries; a read that fails decides them uncovered."""
        addresses = {uri: uri.removesuffix(self._suffix) for uri in uris}
        wanted: dict[tuple[str, str], tuple[_Central, str]] = {
            (c.home, stored_uri(c.src, address)): (c, address)
            for c in self._centrals or ()
            for address in addresses.values()
        }
        rows: list[dict[str, Any]] = []
        heads: dict[tuple[str, str], access_store.ReadHead] = {}
        try:
            # Decision statements: a wrong read retires a person's only readable copy.
            with sequential_reads(), private_work(), decision_reads():
                for part in ch_params.chunks(sorted(wanted)):
                    got, got_heads = await source_access.evidence_rows(self.src.org, part)
                    rows += got
                    heads |= got_heads
                self._named = await self._named_sets(rows, wanted)
        except Exception as e:  # noqa: BLE001 — an unread central copy covers nothing this pass
            log.warning(
                "source %s: central copies unread, nothing covered: %s",
                log_value(self.src.source_id),
                type(e).__name__,
            )
            self._decided.update(dict.fromkeys(uris, False))
            return
        admitted: set[str] = set()
        for row in rows:
            pair = (str(row.get("namespace") or ""), str(row.get("source_uri") or ""))
            if (hit := wanted.get(pair)) is None:
                continue
            head = heads.get(pair)
            if row.get("superseded_at") is not None or (head and head.serving.deleted):
                continue
            if self._admits(hit[0], row):
                admitted.add(hit[1])
        self._decided.update({uri: address in admitted for uri, address in addresses.items()})

    async def _named_sets(
        self, rows: list[dict[str, Any]], wanted: dict[tuple[str, str], tuple[_Central, str]]
    ) -> set[tuple[str, str]]:
        """The (home, set id) of the presenter sets the observed central copies among
        `rows` name that name the owner: one statement for the page, none when no observed
        central copy is among them."""
        sets: set[tuple[str, str]] = set()
        spellings: set[str] = set()
        for row in rows:
            pair = (str(row.get("namespace") or ""), str(row.get("source_uri") or ""))
            hit = wanted.get(pair)
            if hit is None or not hit[0].presenter_spellings:
                continue
            access = access_list.from_json(str(row.get("access_json") or ""))
            if access.presenters:
                sets.add((pair[0], access.presenters))
                spellings.update(hit[0].presenter_spellings)
        if not sets:
            return set()
        return await presenter_store.sets_naming(
            self.src.org,
            {home for home, _ in sets},
            {set_id for _, set_id in sets},
            spellings,
        )

    def _admits(self, c: _Central, row: dict[str, Any]) -> bool:
        """Whether `row`, a live copy at `c`'s home, is `c`'s and admits the owner: a
        collection-wide one by the role `cover_for` checked, a per-item one by a spelling
        of the owner's its list names, an observed one by its presenter set naming the
        owner (`_named_sets`)."""
        if copy_tag(c.src) not in (row.get("tags") or ()):
            return False
        if not c.per_item:
            return True
        access = access_list.from_json(str(row.get("access_json") or ""))
        if c.presenter_spellings:
            return bool(access.presenters) and (c.home, access.presenters) in self._named
        named = access_list.named_only(access)
        return access_list.allows(named, subject=self.src.owner_subject, emails=self._spellings)


async def cover_for(src: KnowledgeSource, detail: dict[str, Any]) -> Cover | None:
    """The cover of a connected source's turn, from its sync-state `detail`
    (`connected_tenant`), or of an observed source's pass, from the tenant its options
    keep; None for any other source and a kind that reports no tenant. A tenant that does
    not read is unknown this turn."""
    if src.kind not in TENANT_KINDS:
        return None
    if is_observed(src):
        return Cover(src, src.tenant_key)
    if src.credential_mode != "connected":
        return None
    try:
        tenant = await connected_tenant(src, detail)
    except Exception as e:  # noqa: BLE001 — an unread tenant covers nothing this pass
        log.warning(
            "source %s: tenant unread, nothing covered: %s",
            log_value(src.source_id),
            type(e).__name__,
        )
        tenant = ""
    return Cover(src, tenant)


async def _centrals_for(
    src: KnowledgeSource, found: list[KnowledgeSource]
) -> tuple[list[_Central], frozenset[str]]:
    """The central copies of `found` that may cover for `src`'s owner, with the owner's
    spellings a per-item list is matched against: a collection-wide one whose namespace the
    owner's grants read, a per-item one whose list is current, and an observed one the
    owner presents to with a current listing (`_presented`). For an observed `src`, only
    a collection-wide one in its own collection, which each of its presenters reads. A
    standing check that fails drops the copies it decides this pass."""
    if is_observed(src):
        own = [r for r in found if r.access == NAMESPACE_ACCESS and r.namespace == src.namespace]
        return [_Central(r, r.namespace, per_item=False) for r in own], frozenset()
    centrals = [c for r in found if r.access == NAMESPACE_ACCESS for c in await _by_role(src, r)]
    per_item = [r for r in found if r.access == MIRRORED_ACCESS]
    watched = [r for r in found if is_observed(r)]
    if not per_item and not watched:
        return centrals, frozenset()
    try:
        spelled: frozenset[str] = frozenset()
        if per_item:
            spelled = frozenset(
                aliases.lowered(await aliases.aliases_of(src.org, src.owner_subject))
            )
            centrals += await _current_lists(src.org, per_item)
        if watched:
            centrals += await _presented(src, watched)
        return centrals, spelled
    except Exception as e:  # noqa: BLE001 — unread spellings or listings cover nothing this pass
        log.warning(
            "source %s: per-item standing unread, none covered: %s",
            log_value(src.source_id),
            type(e).__name__,
        )
        return [c for c in centrals if not c.per_item], frozenset()


async def _by_role(src: KnowledgeSource, central_src: KnowledgeSource) -> list[_Central]:
    """`central_src`, a collection-wide copy, as a central `src`'s owner may be covered
    by: one whose namespace the owner's own grants let them read; none when the grants
    do not read."""
    try:
        role = await sharing.person_role(src.org, src.owner_subject, central_src.namespace)
    except Exception as e:  # noqa: BLE001 — a role that does not read covers nothing this pass
        log.warning(
            "source %s: owner's role unread, %s covers nothing: %s",
            log_value(src.source_id),
            log_value(central_src.source_id),
            type(e).__name__,
        )
        return []
    if role is None or role < Role.VIEWER:
        return []
    return [_Central(central_src, central_src.namespace, per_item=False)]


async def live_homes(org: str, namespaces: Iterable[str]) -> dict[str, str]:
    """{namespace: its live mirror} of each of `namespaces` that has exactly one, where a
    mirrored source's turns write its copies and its own sync state; one statement, none
    for no namespace. Called inside the caller's read scope."""
    names = sorted(set(namespaces))
    if not names:
        return {}
    homes: dict[str, list[str]] = {}
    for mirror, namespace in (await mirrors_repo.mirrors_of(org, names, live_only=True)).items():
        homes.setdefault(namespace, []).append(mirror)
    return {namespace: found[0] for namespace, found in homes.items() if len(found) == 1}


async def _current_lists(org: str, per_item: list[KnowledgeSource]) -> list[_Central]:
    """The per-item sources of `per_item` whose lists are current: each in its namespace's
    one live mirror, whose last listing started within the permission bound."""
    with sequential_reads(), decision_reads():
        homes = await live_homes(org, (r.namespace for r in per_item))
        pairs = {(homes[r.namespace], r.source_id): r for r in per_item if r.namespace in homes}
        rows = await access_store.listings(org, list(pairs))
    bound = int(settings.knowledge_source_acl_stale_seconds)
    at = source_access.now()
    current = {
        (str(r["namespace"]), str(r["source_id"]))
        for r in rows
        if fresh(r["started_at"], at, bound)
    }
    return [_Central(r, pair[0], per_item=True) for pair, r in pairs.items() if pair in current]


async def _presented(src: KnowledgeSource, watched: list[KnowledgeSource]) -> list[_Central]:
    """The observed sources of `watched` that may cover for `src`'s owner: each in its
    namespace's one live mirror to which the owner's own presenter row is presenting with
    a complete listing that ended within the permission bound (`observed.fresh`), matched
    by the owner's login handle as the directory gives it."""
    handle = await aliases.canonical_subject(src.org, src.owner_subject)
    spellings = tuple(
        sorted(
            {
                *source_access.person_spellings(src.owner_subject),
                *source_access.person_spellings(handle),
            }
        )
    )
    with sequential_reads(), decision_reads():
        homes = await live_homes(src.org, (r.namespace for r in watched))
        rows = await presenter_store.own_rows(src.org, {r.source_id for r in watched}, spellings)
    bound_s = int(settings.knowledge_source_acl_stale_seconds)
    at = source_access.now()
    return [
        _Central(r, homes[r.namespace], per_item=True, presenter_spellings=spellings)
        for r in watched
        if r.namespace in homes
        and (row := rows.get(r.source_id)) is not None
        and observed.fresh(row, bound_s, at)
    ]


@contextmanager
def bound(cover: Cover | None) -> Iterator[None]:
    """Bind `cover` for the turn that runs in the block."""
    token = _CURRENT.set(cover)
    try:
        yield
    finally:
        _CURRENT.reset(token)


def current() -> Cover | None:
    """The cover bound for the running turn, None outside a connected turn."""
    return _CURRENT.get()


async def prefetch(uris: Iterable[str], *, credential: Credential = "") -> None:
    """Decide the copy addresses `uris` of the running turn's listing a page at a time,
    asking the upstream with `credential`, the token the turn holds, for a tenant not yet
    known; nothing outside a connected turn."""
    if (cover := current()) is not None:
        await cover.prefetch(uris, credential=credential)
