"""Access to private review candidates: unapproved definitions, which may contain a
team's queries, and a curator's drafts, which no person has read yet."""

from __future__ import annotations

from collections.abc import Sequence

from server.memory.domain.definitions import PRIVATE_CANDIDATE_KINDS
from server.observability import degradations
from server.settings import settings


async def private_candidates_visible(
    org: str, namespace: str, *, hides_answer: bool = True
) -> bool:
    """Whether the caller reads `namespace`'s private candidates."""
    return bool(await private_candidates_visible_in(org, [namespace], hides_answer=hides_answer))


async def private_candidates_visible_in(
    org: str, namespaces: Sequence[str], *, hides_answer: bool = True, found: bool = False
) -> list[str]:
    """Those of `namespaces`, in order, whose private candidates (`PRIVATE_CANDIDATE_KINDS`)
    the caller reads: only a namespace admin does. Asked through one gate, it reads the
    caller's grants once. For a platform admin's checks that no claim or grant covers, it
    reads the org's repository registry once when it asks about two or more namespaces
    (`repositories_read_once`). An admin check that could not be verified withholds the
    candidates and marks the request the server's, unless `hides_answer` is False
    (`authz.CachedGate`) or `found` says Loom found the namespaces itself (an org-wide
    rollup): then it is noted instead (`identity: candidate_admin_unverified`), naming no
    namespace."""
    from server.auth.authz import CachedGate
    from server.auth.context import current_auth
    from server.auth.directory import repositories_read_once
    from server.operations.base import Role

    auth = current_auth()
    if auth is None:
        return [] if settings.auth_actually_required() else list(namespaces)
    gate = CachedGate(auth, org, hides_answer=hides_answer)
    with repositories_read_once(namespaces):
        if not found:
            return [ns for ns in namespaces if await gate.admits(ns, Role.ADMIN)]
        verdicts = [(ns, await gate.verdict(ns, Role.ADMIN)) for ns in namespaces]
    if any(verdict is None for _, verdict in verdicts):
        degradations.partial("identity", "candidate_admin_unverified")
    return [ns for ns, verdict in verdicts if verdict]


async def candidate_visible(
    org: str, namespace: str, source_kind: str, *, hides_answer: bool = True
) -> bool:
    """Ordinary learnings remain reader-visible; a private candidate needs admin."""
    return source_kind not in PRIVATE_CANDIDATE_KINDS or await private_candidates_visible(
        org, namespace, hides_answer=hides_answer
    )
