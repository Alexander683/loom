"""A grant that adds a reader to a source read by every reader of its collection, over the
real operations in this process (HTTP and MCP), on a server that requires a token and
whose every replica keeps acknowledgements.

The org admin `ana` makes the collections `top`, `mid` under it and `leaf` under that,
and `leaf` holds a worker source of per-item content acknowledged at the people who read
it then. A grant on `leaf`, `mid` or `top` that adds a person is refused
`acknowledgement_stale` without its pair; its dry run lists the source with both counts
and grants nothing, and the confirm with its hash grants and stores the new count. A
grant that adds no one takes no pair, a confirm after another grant moved the count is
`preview_changed`, MCP is refused even with the hash, and a `public` grant above the
source leaves its count to no renewal. An invitation of someone in the org and the
approval of a join take the same pair; a join that would add a reader waits for an admin,
and one that adds none past the count grants at once.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from server.core import instances
from tests.integration import _in_process
from tests.integration._resources import unique_org

WORKER = "sa:fleet:scout"
NAME = "notes"
ITEM = "page-1"
DIGEST = "ab" * 32


@dataclass
class Wide:
    """The operations of one org over HTTP and MCP in this process, and its org admin."""

    http: httpx.AsyncClient
    org: str
    mint: Callable[..., str]
    admin: str = ""

    def person(self, subject: str, *roles: str) -> str:
        """A dashboard session of the person `subject` on every namespace of the org."""
        return self.mint(
            org=self.org,
            namespaces=["*"],
            roles=list(roles),
            subject=subject,
            is_service_account=False,
            session_id=uuid.uuid4().hex,
            first_party=True,
            ttl_seconds=1800,
        )

    async def post(self, token: str, op: str, body: dict[str, Any]) -> httpx.Response:
        return await self.http.post(
            f"/v1/{op}",
            json={"org": self.org, **body},
            headers={"Authorization": f"Bearer {token}"},
        )

    async def ok(self, token: str, op: str, body: dict[str, Any]) -> dict[str, Any]:
        r = await self.post(token, op, body)
        assert r.status_code == 200, f"{op}: {r.status_code} {r.text[:400]}"
        answer: dict[str, Any] = r.json()
        return answer

    async def refused(self, op: str, body: dict[str, Any], reason: str) -> dict[str, Any]:
        """The admin's `op` refused 409 for `reason`: its detail."""
        r = await self.post(self.admin, op, body)
        assert r.status_code == 409, f"{op}: {r.status_code} {r.text[:400]}"
        detail: dict[str, Any] = r.json()["detail"]
        assert detail["reason"] == reason, detail
        return detail

    async def mcp(self, token: str, op: str, body: dict[str, Any]) -> dict[str, Any]:
        """The tool result of a `loom_op` call of `op` over MCP."""
        call = {"name": "loom_op", "arguments": {"op": op, "arguments": {"org": self.org, **body}}}
        r = await self.http.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call},
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
        assert r.status_code == 200, r.text[:400]
        reply = r.json()
        assert "result" in reply, json.dumps(reply)[:400]
        result: dict[str, Any] = reply["result"]
        return result


@pytest.fixture
async def wide(
    monkeypatch: pytest.MonkeyPatch, mint_test_token: Any, worker_source_org: Any
) -> AsyncIterator[Wide]:
    async def every_replica(_migration: int) -> bool:
        return True  # this process sends no heartbeat, and keeps no earlier answer

    monkeypatch.setattr(instances, "fleet_at_cached", every_replica)
    org = worker_source_org(unique_org("wide-ack-grants"))
    async with _in_process.served(monkeypatch) as http:
        w = Wide(http, org, mint_test_token)
        w.admin = w.person("ana", "org_admin", "admin", "writer")
        yield w


def _source(org: str, namespace: str, readers: int) -> Any:
    """A worker source of `namespace` read by every reader there, of per-item content,
    acknowledged at `readers` over the exposure its one item names."""
    from server.knowledge.domain import exposure
    from server.knowledge.domain.assigned_source import (
        AssignedItem,
        AssignedSourceConfig,
        encode_assigned_source,
    )
    from server.knowledge.domain.sources import NAMESPACE_ACCESS

    row = encode_assigned_source(
        org=org,
        namespace=namespace,
        name=NAME,
        source_id=str(uuid.uuid4()),
        worker_subject=WORKER,
        registrant="host-control",
        access=NAMESPACE_ACCESS,
        config=AssignedSourceConfig(
            version=1,
            reader="pages",
            ref="notes-1",
            generation=1,
            profile_digest=DIGEST,
            selection="selected",
            changed_since=True,
            max_documents=40,
            paused=True,
        ),
        items=(AssignedItem(id=ITEM),),
    )
    shown = exposure.stored_exposure(exposure.item_roots([{"id": ITEM}]), counted=0)
    ack = exposure.ack_record("2026-12-01T09:30:00Z", readers, "c" * 64, shown)
    return exposure.with_ack(row, ack=ack, rights={"value": exposure.PER_ITEM_RIGHTS})


async def _acknowledged(org: str, namespace: str) -> int:
    """A source of `namespace` acknowledged at the people who read it now: their count."""
    from server.identity.app import collection_readers
    from server.knowledge.store import sources

    count = (await collection_readers.readers(org, namespace)).count
    await sources.insert_assigned_source(_source(org, namespace, count))
    return count


async def _stored(org: str, namespace: str) -> Any:
    from server.core.ch import own_write_reads
    from server.knowledge.store import sources

    with own_write_reads():
        held = await sources.get_source(org, namespace, NAME)
    assert held is not None
    return held


async def _grant_of(org: str, namespace: str, subject: str) -> Any:
    """The live row, active or pending, of `subject` on `namespace`; None for none."""
    from server.core.ch import own_write_reads
    from server.identity.store import grants as grants_repo

    with own_write_reads():
        return await grants_repo.find_any_grant(org, namespace, subject)


async def _group(org: str, *members: str) -> str:
    """A directory group of `members` (`user:<id>`): its grant subject."""
    from server.identity.app import scim_groups

    group_id = f"eng{uuid.uuid4().hex[:8]}"
    row = scim_groups.group_row(
        org, group_id, display_name="Engineering", external_id="", members=list(members)
    )
    await scim_groups._write(row, event="scim.group_created", actor="scim")
    return f"group:{group_id}"


@dataclass(frozen=True)
class Tree:
    top: str
    mid: str
    leaf: str
    # The people who read `leaf`, at which its source is acknowledged.
    readers: int


async def _tree(w: Wide) -> Tree:
    tag = uuid.uuid4().hex[:6]
    top, mid, leaf = f"col-top-{tag}", f"col-mid-{tag}", f"col-leaf-{tag}"
    await w.ok(w.admin, "collection.create", {"namespace": top})
    await w.ok(w.admin, "collection.create", {"namespace": mid, "parent": top})
    await w.ok(w.admin, "collection.create", {"namespace": leaf, "parent": mid})
    return Tree(top, mid, leaf, await _acknowledged(w.org, leaf))


def _listed(renewals: list[dict[str, Any]]) -> list[tuple[str, str, int, int]]:
    return [
        (r["namespace"], r["name"], r["reader_count"], r["reader_count_after"]) for r in renewals
    ]


async def _previewed(
    w: Wide, op: str, body: dict[str, Any], at: str, counts: tuple[int, int]
) -> dict[str, Any]:
    """`op` refused `acknowledgement_stale` without its hash, naming the source of `at`,
    then its dry run listing that source with `counts`: the dry run's answer."""
    detail = await w.refused(op, body, "acknowledgement_stale")
    assert detail["sources"] == [f"{at}/{NAME}"]
    dry = await w.ok(w.admin, op, {**body, "dry_run": True})
    renewal = dry["renewal"]
    assert _listed(renewal["renewals"]) == [(at, NAME, *counts)]
    assert renewal["renewals_truncated"] is False
    assert [root["id"] for root in renewal["renewals"][0]["exposure"]["roots"]] == [ITEM]
    assert len(renewal["preview_sha256"]) == 64
    held = await _stored(w.org, at)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (counts[0], "")
    return dry


async def _confirmed(
    w: Wide, op: str, body: dict[str, Any], dry: dict[str, Any], at: str, after: int
) -> dict[str, Any]:
    """`op` sent with its dry run's hash: renewed, the source of `at` storing `after` and
    never stamped due."""
    done = await w.ok(w.admin, op, {**body, "preview_sha256": dry["renewal"]["preview_sha256"]})
    assert done["renewal"] is None and done["renewed_truncated"] is False
    assert [(r["namespace"], r["name"], r["reader_count_after"]) for r in done["renewed"]] == [
        (at, NAME, after)
    ]
    held = await _stored(w.org, at)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (after, "")
    return done


async def test_a_grant_that_adds_a_reader_renews_the_acknowledgement_with_its_pair(
    wide: Wide,
) -> None:
    """Fails when a grant on the source's collection, the one above it or the one above
    that adds people past the acknowledged count without the pair, when its dry run grants
    anything or lists the source otherwise, when the confirm does not store the new count,
    when a grant that adds no one is asked for a pair, or when the source card's Renew
    does not name the source's item and the readers it has now."""
    w = wide
    t = await _tree(w)
    n = t.readers

    dee = {"namespace": t.leaf, "subject": "dee", "role": "viewer"}
    dry = await _previewed(w, "grants.create", dee, t.leaf, (n, n + 1))
    assert (dry["granted"], dry["granted_at"]) == (False, None)
    assert await _grant_of(w.org, t.leaf, "dee") is None
    done = await _confirmed(w, "grants.create", dee, dry, t.leaf, n + 1)
    assert done["granted"] is True and done["granted_at"]
    assert (await _grant_of(w.org, t.leaf, "dee")).role == "viewer"
    # The same grant again adds no one.
    again = await w.ok(w.admin, "grants.create", dee)
    assert (again["renewal"], again["renewed"]) == (None, [])

    eli = {"namespace": t.mid, "subject": "eli", "role": "viewer"}
    dry = await _previewed(w, "grants.create", eli, t.leaf, (n + 1, n + 2))
    await _confirmed(w, "grants.create", eli, dry, t.leaf, n + 2)

    group = await _group(w.org, "user:eve", "user:fay")
    engineers = {"namespace": t.top, "subject": group, "role": "viewer"}
    dry = await _previewed(w, "grants.create", engineers, t.leaf, (n + 2, n + 4))
    await _confirmed(w, "grants.create", engineers, dry, t.leaf, n + 4)

    card = {"namespace": t.leaf, "name": NAME}
    shown = await w.ok(w.admin, "knowledge.source.update", {**card, "dry_run": True})
    assert [root["id"] for root in shown["exposure"]["roots"]] == [ITEM]
    assert shown["reader_count"] == n + 4
    await w.ok(
        w.admin, "knowledge.source.update", {**card, "collection_wide_ack": shown["ack_hash"]}
    )
    held = await _stored(w.org, t.leaf)
    assert held.collection_wide_ack["reader_count"] == n + 4
    assert held.collection_wide_ack["preview_sha256"] == shown["ack_hash"]


async def test_a_confirm_after_another_grant_moved_the_count_is_refused(wide: Wide) -> None:
    """Fails when a confirm whose dry run counted readers another grant has since added
    to grants under the old count instead of answering `preview_changed`."""
    w = wide
    t = await _tree(w)
    n = t.readers
    gil = {"namespace": t.mid, "subject": "gil", "role": "viewer"}
    first = await _previewed(w, "grants.create", gil, t.leaf, (n, n + 1))

    hal = {"namespace": t.leaf, "subject": "hal", "role": "viewer"}
    dry = await _previewed(w, "grants.create", hal, t.leaf, (n, n + 1))
    await _confirmed(w, "grants.create", hal, dry, t.leaf, n + 1)

    stale = {**gil, "preview_sha256": first["renewal"]["preview_sha256"]}
    await w.refused("grants.create", stale, "preview_changed")
    assert await _grant_of(w.org, t.mid, "gil") is None
    dry = await _previewed(w, "grants.create", gil, t.leaf, (n + 1, n + 2))
    await _confirmed(w, "grants.create", gil, dry, t.leaf, n + 2)


async def test_the_same_grant_over_mcp_is_refused_with_its_hash(wide: Wide) -> None:
    """Fails when a grant that adds a reader past the acknowledgement lands over MCP,
    where no person confirms it, even with the hash of its dry run."""
    w = wide
    t = await _tree(w)
    ian = {"namespace": t.mid, "subject": "ian", "role": "viewer"}
    dry = await _previewed(w, "grants.create", ian, t.leaf, (t.readers, t.readers + 1))

    sent = {**ian, "preview_sha256": dry["renewal"]["preview_sha256"]}
    result = await w.mcp(w.admin, "grants.create", sent)
    assert result.get("isError") is True, result
    refusal = result["structuredContent"]
    assert (refusal["code"], refusal["reason"]) == ("PRECONDITION_FAILED", "acknowledgement_stale")
    assert refusal["sources"] == [f"{t.leaf}/{NAME}"]
    assert await _grant_of(w.org, t.mid, "ian") is None
    held = await _stored(w.org, t.leaf)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (t.readers, "")


async def test_a_public_grant_takes_no_renewal_and_a_later_grant_under_it_none(
    wide: Wide,
) -> None:
    """Fails when the confirm of a `public` grant above the source renews or stamps it,
    or when a later grant on that collection, whose reach no count states any more, is
    asked for the pair."""
    w = wide
    t = await _tree(w)
    public = {"namespace": t.top, "subject": "public", "role": "viewer"}
    preview = (await w.ok(w.admin, "grants.create", {**public, "dry_run": True}))["preview"]
    sent = {**public, "preview_sha256": preview["preview_sha256"]}
    opened = await w.ok(w.admin, "grants.create", sent)
    assert opened["granted"] is True and opened["renewed"] == []
    held = await _stored(w.org, t.leaf)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (t.readers, "")

    group = await _group(w.org, "user:eve", "user:fay")
    engineers = {"namespace": t.top, "subject": group, "role": "viewer"}
    later = await w.ok(w.admin, "grants.create", engineers)
    assert later["granted"] is True and (later["renewal"], later["renewed"]) == (None, [])
    held = await _stored(w.org, t.leaf)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (t.readers, "")


async def test_an_invitation_of_someone_in_the_org_takes_the_pair(wide: Wide) -> None:
    """Fails when an invitation that grants a person in the org at once adds a reader
    without the pair, when its dry run grants or emails anything or answers otherwise
    than the grant, or when its confirm leaves the source due."""
    w = wide
    t = await _tree(w)
    n = t.readers
    elsewhere = f"col-else-{uuid.uuid4().hex[:6]}"
    await w.ok(w.admin, "collection.create", {"namespace": elsewhere})
    await w.ok(
        w.admin, "grants.create", {"namespace": elsewhere, "subject": "dee", "role": "viewer"}
    )

    invite = {"namespace": t.top, "to": "dee", "role": "viewer"}
    dry = await _previewed(w, "grants.invite", invite, t.leaf, (n, n + 1))
    assert (dry["outcome"], dry["subject"], dry["emailed"], dry["invite_id"]) == (
        "granted",
        "dee",
        False,
        "",
    )
    assert await _grant_of(w.org, t.top, "dee") is None
    done = await _confirmed(w, "grants.invite", invite, dry, t.leaf, n + 1)
    assert (done["outcome"], done["subject"]) == ("granted", "dee")
    assert (await _grant_of(w.org, t.top, "dee")).role == "viewer"


async def test_a_join_that_would_add_a_reader_waits_for_an_admin_who_renews_with_the_approval(
    wide: Wide, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On an ordinary namespace any member may join: fails when a join that would add a
    reader past the acknowledgement grants at once rather than filing a request its
    admins are told of, when the approval lands without the pair or its dry run decides
    anything, when a reject or the approval of an elevation of someone who reads already
    is asked for one, or when a join that adds none past the count waits."""
    import server.identity.app.namespace_membership as membership

    told: list[dict[str, Any]] = []

    async def tell_admins(*_: Any, **kw: Any) -> None:
        told.append(kw)

    monkeypatch.setattr(membership, "tell_admins", tell_admins)
    w = wide
    team = f"team-{uuid.uuid4().hex[:6]}"
    await w.ok(
        w.admin,
        "namespace.register",
        {"namespace": team, "owner_email": "ana", "join_policy": "open"},
    )
    n = await _acknowledged(w.org, team)

    gus = w.person("gus", "viewer", "writer")
    asked = await w.ok(gus, "namespace.join", {"namespace": team, "role": "viewer"})
    assert (asked["joined"], asked["status"]) == (False, "pending")
    assert [t["requester"] for t in told] == ["gus"]
    assert (await _grant_of(w.org, team, "gus")).status == "pending"

    approve = {"namespace": team, "subject": "gus"}
    dry = await _previewed(w, "grants.approve", approve, team, (n, n + 1))
    assert (dry["decision"], dry["role"]) == ("approve", "viewer") and dry["decided_at"]
    assert (await _grant_of(w.org, team, "gus")).status == "pending"
    done = await _confirmed(w, "grants.approve", approve, dry, team, n + 1)
    assert (done["decision"], done["role"]) == ("approve", "viewer")
    assert (await _grant_of(w.org, team, "gus")).status in ("active", "")

    # Asking for more: gus reads already, so the approval adds no one.
    more = await w.ok(gus, "namespace.join", {"namespace": team, "role": "writer"})
    assert more["status"] == "pending"
    raised = await w.ok(w.admin, "grants.approve", approve)
    assert (raised["role"], raised["renewal"], raised["renewed"]) == ("writer", None, [])

    hal = w.person("hal", "viewer")
    assert (await w.ok(hal, "namespace.join", {"namespace": team, "role": "viewer"}))[
        "status"
    ] == "pending"
    rejected = await w.ok(
        w.admin, "grants.approve", {**approve, "subject": "hal", "decision": "reject"}
    )
    assert (rejected["decision"], rejected["renewed"]) == ("reject", [])
    held = await _stored(w.org, team)
    assert (held.collection_wide_ack["reader_count"], held.ack_due_at) == (n + 1, "")

    await _recounted(w.org, team, 100)
    ivy = w.person("ivy", "viewer")
    joined = await w.ok(ivy, "namespace.join", {"namespace": team, "role": "viewer"})
    assert (joined["joined"], joined["status"]) == (True, "active")
    assert "ivy" not in [t["requester"] for t in told]
    assert (await _stored(w.org, team)).ack_due_at == ""


async def _recounted(org: str, namespace: str, readers: int) -> None:
    """The source of `namespace` acknowledged at `readers`, as it stands otherwise."""
    from server.knowledge.domain import exposure
    from server.knowledge.store import sources

    held = await _stored(org, namespace)
    ack = {**held.collection_wide_ack, "reader_count": readers}
    await sources.insert_assigned_source(exposure.with_ack(held, ack=ack))
