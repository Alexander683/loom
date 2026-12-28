"""Who reads what a collection holds: the people its live grants, and those of the
collections above it, admit, each group expanded through its directory members.

A collection-wide source's acknowledgement records this count, and a grant that adds a
person to it renews the acknowledgement first (`server.knowledge.app.collection_wide_ack`).
Only people count: an agent, a service account and a token's own claims read no
acknowledgement. A grant to `everyone` counts every person who holds a live grant anywhere
in the org, and a `public` grant is reach no count states, which the answer says apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from server.auth import sharing
from server.auth.bot_flags import is_person_subject
from server.core.principals import GROUP, ORG_WIDE, PUBLIC
from server.identity.store import grants as grants_repo


@dataclass(frozen=True)
class Readers:
    """The people a place's grants admit, lower-cased, and whether a `public` grant opens
    it past them."""

    people: frozenset[str]
    public: bool

    @property
    def count(self) -> int:
        return len(self.people)


async def lineage(org: str, namespace: str) -> list[str]:
    """`namespace` and, for a collection, the collections above it, nearest first."""
    if not sharing.is_collection(namespace):
        return [namespace]
    return (await sharing.tree(org)).lineage(namespace)


async def below(org: str, namespace: str) -> list[str]:
    """`namespace` and, for a collection, every collection under it."""
    if not sharing.is_collection(namespace):
        return [namespace]
    return [namespace, *(await sharing.tree(org)).below(namespace)]


async def readers(org: str, namespace: str) -> Readers:
    """The readers of `namespace` through the live grants on its lineage, read past every
    write a replica acknowledged."""
    return (await widened_in(org, [namespace], ()))[namespace][0]


async def widened_in(
    org: str, namespaces: Sequence[str], adding: Sequence[str], *, written_on: str = ""
) -> dict[str, tuple[Readers, Readers]]:
    """The readers of each of `namespaces` before and after `adding` is granted there: one
    read of the grants on every lineage, the org's people read once when either grants
    `everyone`, and the members of every group named once. `written_on` names the place
    whose grants to `adding` are written already: the readers before leave those grants
    out, and `adding` out of the org's people an `everyone` grant counts, so a check after
    the write still counts the readers it added."""
    lines = {ns: await lineage(org, ns) for ns in namespaces}
    places = sorted({place for line in lines.values() for place in line})
    on: dict[str, set[str]] = {}
    for place, subject, _ in await grants_repo.lineage_grants(org, places):
        on.setdefault(place, set()).add(subject.strip().lower())
    added = {s.strip().lower() for s in adding}
    if written_on in on:
        on[written_on] -= added
    held: dict[str, set[str]] = {
        ns: set().union(*(on.get(p, ()) for p in line)) for ns, line in lines.items()
    }
    named = added.union(*held.values())
    everyone = set(await grants_repo.org_people(org)) if named & ORG_WIDE else set()
    groups = {s for s in named if s.startswith(GROUP)}
    members = {g.lower(): m for g, m in (await sharing.group_members(org, groups)).items()}

    org_before = everyone - added if written_on else everyone

    def admitted(subjects: set[str], org_wide: set[str]) -> Readers:
        people = {s for s in subjects if is_person_subject(s)}
        if subjects & ORG_WIDE:
            people |= org_wide
        for group in subjects & members.keys():
            people.update(m.lower() for m in members[group] if is_person_subject(m))
        return Readers(frozenset(people), PUBLIC in subjects)

    widened = {}
    for ns, subjects in held.items():
        before = admitted(subjects, org_before)
        widened[ns] = (before, admitted(subjects | added, everyone) if added else before)
    return widened


async def opened_publicly(org: str, namespace: str) -> bool:
    """Whether a live `public` grant on `namespace`'s lineage opens it past any count of
    its readers."""
    granted = await grants_repo.lineage_grants(org, await lineage(org, namespace))
    return any(subject.strip().lower() == PUBLIC for _, subject, _ in granted)


__all__ = [
    "Readers",
    "below",
    "lineage",
    "opened_publicly",
    "readers",
    "widened_in",
]
