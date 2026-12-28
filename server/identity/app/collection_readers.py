"""Who reads what a collection holds: the people its live grants, and those of the
collections above it, admit, each group expanded through its directory members.

A collection-wide source's acknowledgement records this count, and a grant that raises it
renews the acknowledgement first (`server.knowledge.app.collection_wide_ack`). Only people
count: an agent, a service account and a token's own claims read no acknowledgement. A
grant to `everyone` counts every person who holds a live grant anywhere in the org, and a
`public` grant is reach no count states, which the answer says apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from server.auth import sharing
from server.auth.bot_flags import is_person_subject
from server.core.principals import EVERYONE, GROUP, PUBLIC
from server.identity.store import grants as grants_repo

# The subjects that name every person of the org.
_ORG_WIDE = frozenset({EVERYONE, "*"})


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


async def readers(org: str, namespace: str, *, adding: Sequence[str] = ()) -> Readers:
    """The readers of `namespace` through the live grants on its lineage, read past every
    write a replica acknowledged, with the subjects `adding` granted there too."""
    granted = await grants_repo.lineage_grants(org, await lineage(org, namespace))
    subjects = {s.strip().lower() for _, s, _ in granted} | {s.strip().lower() for s in adding}
    people = {s for s in subjects if is_person_subject(s)}
    if subjects & _ORG_WIDE:
        people.update(await grants_repo.org_people(org))
    groups = {s for s in subjects if s.startswith(GROUP)}
    for members in (await sharing.group_members(org, groups)).values():
        people.update(m.lower() for m in members if is_person_subject(m))
    return Readers(frozenset(people), PUBLIC in subjects)


__all__ = ["Readers", "below", "lineage", "readers"]
