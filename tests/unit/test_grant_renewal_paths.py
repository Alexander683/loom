"""The grant writes that can add a person who reads, against fakes: where each one renews
a collection-wide source's acknowledgement, files a request instead, or stamps the
source due, and what a dry run leaves unwritten."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest

from server.core.errors import PreconditionFailedError
from server.identity.api.models_grants import (
    AckRenewal,
    GrantRenewalPreview,
    GrantsApproveInput,
    GrantsApproveOutput,
    GrantsCreateInput,
    GrantsInviteInput,
)
from server.identity.app import grants, invites
from server.identity.domain.grants import GrantState
from server.knowledge.api.models_exposure import KnowledgeSourceExposure
from server.knowledge.app import collection_wide_ack
from tests.unit.join_fake import directory_row, wire_join

ORG, NS = "acme", "team-docs"

_RENEWAL = GrantRenewalPreview(
    renewals=[
        AckRenewal(
            namespace=NS,
            name="handbook",
            exposure=KnowledgeSourceExposure(roots=[], more_roots=0, other=0, counted=0),
            reader_count=3,
            reader_count_after=4,
        )
    ],
    preview_sha256="b" * 64,
)


class _Calls:
    """What the fakes saw, in order: `renew` for each renewal asked, `stamp` for each
    stamp, `write` for each grant written."""

    def __init__(self) -> None:
        self.log: list[tuple[str, Any]] = []

    def names(self) -> list[str]:
        return [name for name, _ in self.log]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> _Calls:
    seen = _Calls()

    async def keeping() -> bool:
        return True

    async def renew_for_grant(
        org: str, namespace: str, subject: str, role: str, **kw: Any
    ) -> collection_wide_ack.GrantRenewal:
        seen.log.append(("renew", (subject, role, kw["dry_run"], kw["preview_sha256"])))
        if kw["dry_run"]:
            return collection_wide_ack.GrantRenewal(renewal=_RENEWAL)
        if kw["preview_sha256"] != _RENEWAL.preview_sha256:
            raise PreconditionFailedError("stale", reason="acknowledgement_stale")
        return collection_wide_ack.GrantRenewal(renewed=list(_RENEWAL.renewals))

    async def stamp_widened(org: str, namespace: str, subjects: Any) -> list[Any]:
        seen.log.append(("stamp", list(subjects)))
        return []

    monkeypatch.setattr(collection_wide_ack, "keeping", keeping)
    monkeypatch.setattr(collection_wide_ack, "renew_for_grant", renew_for_grant)
    monkeypatch.setattr(collection_wide_ack, "stamp_widened", stamp_widened)
    return seen


# -- grants.approve


@pytest.fixture
def request_of_bo(monkeypatch: pytest.MonkeyPatch, calls: _Calls) -> _Calls:
    """bo's pending viewer request on NS; the decision's write is recorded, not made."""

    async def find_any_grant(org: str, namespace: str, subject: str, **_: Any) -> GrantState:
        return GrantState(
            role="viewer",
            granted_by="bo",
            status="pending",
            pending_role=None,
            pending_since=datetime(2026, 12, 1, tzinfo=UTC),
        )

    async def decide(input: GrantsApproveInput) -> GrantsApproveOutput:
        calls.log.append(("write", input.decision))
        role = "viewer" if input.decision == "approve" else None
        return GrantsApproveOutput(
            subject=input.subject,
            namespace=input.namespace,
            decision=input.decision,
            role=role,
            decided_at=datetime(2026, 12, 2),
        )

    @contextlib.asynccontextmanager
    async def claim(*_: Any) -> AsyncIterator[None]:
        calls.log.append(("claim", None))
        yield

    monkeypatch.setattr(grants.grants_repo, "find_any_grant", find_any_grant)
    monkeypatch.setattr(grants, "_decide_request", decide)
    monkeypatch.setattr(grants, "grant_change", claim)
    return calls


def _approve(**kw: Any) -> GrantsApproveInput:
    return GrantsApproveInput(org=ORG, namespace=NS, subject="bo@example.com", **kw)


async def test_an_approvals_dry_run_lists_the_renewal_and_decides_nothing(
    request_of_bo: _Calls,
) -> None:
    """Fails when a dry run of an approval writes the grant, or answers no time or role."""
    out = await grants.handle_grants_approve(_approve(dry_run=True))
    assert (out.decision, out.role, out.decided_at is not None) == ("approve", "viewer", True)
    assert out.renewal is not None and [r.name for r in out.renewal.renewals] == ["handbook"]
    assert request_of_bo.names() == ["renew"]


async def test_an_approval_renews_before_its_claim_and_stamps_after_its_row(
    request_of_bo: _Calls,
) -> None:
    """Fails when the renewal runs inside the grant's claim (a sources lease after a grant
    claim), or no stamp follows the row to catch a grant that landed in between."""
    with pytest.raises(PreconditionFailedError):
        await grants.handle_grants_approve(_approve())
    assert request_of_bo.names() == ["renew"]
    request_of_bo.log.clear()
    out = await grants.handle_grants_approve(_approve(preview_sha256=_RENEWAL.preview_sha256))
    assert request_of_bo.names() == ["renew", "claim", "write", "stamp"]
    assert [r.name for r in out.renewed] == ["handbook"]


async def test_a_reject_is_neither_checked_nor_stamped(request_of_bo: _Calls) -> None:
    """Fails when a reject, which adds no reader, asks for a renewal or stamps a source;
    its dry run decides nothing either."""
    await grants.handle_grants_approve(_approve(decision="reject"))
    assert request_of_bo.names() == ["claim", "write"]
    request_of_bo.log.clear()
    out = await grants.handle_grants_approve(_approve(decision="reject", dry_run=True))
    assert request_of_bo.names() == [] and out.decision == "reject"


# -- grants.create's write and adopting a namespace


async def test_a_grant_is_stamped_before_and_after_its_write_under_the_subject_written(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    """Fails when the stamp after the write counts the address sent beside the handle its
    row is written under: one person counted twice stamps a source they already read."""

    async def none(*_: Any, **__: Any) -> None:
        return None

    @contextlib.asynccontextmanager
    async def unheld(*_: Any) -> AsyncIterator[None]:
        yield

    async def create(input: GrantsCreateInput, *_: Any) -> grants.Granted:
        calls.log.append(("write", input.subject))
        return grants.Granted(datetime(2026, 12, 1), "ada", [], None)

    for name in ("_enforce_code_ceiling", "refuse_new_name"):
        monkeypatch.setattr(grants, name, none)
    monkeypatch.setattr(grants, "_group_held", unheld)
    monkeypatch.setattr(grants, "_create_grant", create)
    monkeypatch.setattr("server.auth.identity_index.invited", none)
    ask = GrantsCreateInput(org=ORG, namespace=NS, subject="ada@corp.example.com", role="viewer")
    await grants.store_grant(ask)
    assert calls.log == [
        ("stamp", ["ada@corp.example.com"]),
        ("write", "ada@corp.example.com"),
        ("stamp", ["ada"]),
    ]


async def test_adopting_a_namespace_stamps_before_and_after_its_insert(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    async def no_admins(*_: Any, **__: Any) -> int:
        return 0

    async def insert_rows(rows: list[dict[str, Any]], **_: Any) -> None:
        calls.log.append(("write", [r["subject"] for r in rows]))

    monkeypatch.setattr(grants.grants_repo, "count_active_admins", no_admins)
    monkeypatch.setattr(grants.grants_repo, "insert_rows", insert_rows)
    assert await grants.adopt_namespace(ORG, NS, "cy", actor="ops") is not None
    assert calls.log == [("stamp", ["cy"]), ("write", ["cy"]), ("stamp", ["cy"])]


# -- grants.invite


async def test_an_invitations_dry_run_grants_and_emails_nothing(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls
) -> None:
    """Fails when a dry run of an invitation of someone in the org writes the grant or
    sends the notice, or answers otherwise than the grant would."""

    async def canonical(org: str, subject: str, **_: Any) -> str:
        return "ada" if subject == "ada@corp.example.com" else subject

    async def store_grant(*_: Any, **__: Any) -> Any:
        raise AssertionError("a dry run writes no grant")

    async def notify(*_: Any, **__: Any) -> bool:
        raise AssertionError("a dry run emails no one")

    monkeypatch.setattr("server.auth.aliases.canonical_subject", canonical)
    monkeypatch.setattr(invites, "store_grant", store_grant)
    monkeypatch.setattr(invites, "_notify", notify)
    monkeypatch.setattr(invites, "mail_maker", lambda: "ann")
    ask = GrantsInviteInput(
        org=ORG, namespace=NS, to="ada@corp.example.com", role="viewer", dry_run=True
    )
    out = await invites._granted(ask, "ada@corp.example.com", notify="ada@corp.example.com")
    assert (out.outcome, out.subject, out.emailed, out.invite_id) == ("granted", "ada", False, "")
    assert out.renewal is not None and out.renewal.renewals == _RENEWAL.renewals


def test_an_invitations_dry_run_audits_as_one_and_names_no_invitation() -> None:
    """Fails when the audit row of a dry run reads as a grant or an invitation made."""
    ask = GrantsInviteInput(org=ORG, namespace=NS, to="m@example.com", role="viewer", dry_run=True)
    invited = {"outcome": "invited", "role": "viewer", "subject": "", "invite_id": ""}
    assert invites.invite_audit_subject(ask, invited) == {
        "org": ORG,
        "namespace": NS,
        "role": "viewer",
        "outcome": "invited",
        "dry_run": True,
    }
    granted = {"outcome": "granted", "role": "viewer", "subject": "ada"}
    assert invites.invite_audit_subject(ask, granted)["dry_run"] is True
    sent = ask.model_copy(update={"dry_run": False})
    assert "dry_run" not in invites.invite_audit_subject(sent, granted)


# -- namespace.join


def _join() -> Any:
    from server.identity.api.models import NamespaceJoinInput

    return NamespaceJoinInput(org=ORG, namespace=NS, role="viewer")


@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    import server.identity.app.namespace_membership as ns

    mailed: list[dict[str, Any]] = []

    async def tell_admins(*_: Any, **kw: Any) -> None:
        mailed.append(kw)

    monkeypatch.setattr(ns, "tell_admins", tell_admins)
    return mailed


async def test_a_join_that_would_widen_an_acknowledged_source_becomes_a_request(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls, told: list[dict[str, Any]]
) -> None:
    """Fails when an open join adds a reader past a source's acknowledgement at once (a
    stamp would let anyone who may join withhold it from every reader) instead of filing
    a request the namespace's admins decide."""
    import server.identity.app.namespace_membership as ns

    async def stale(org: str, namespace: str, subjects: Any) -> list[Any]:
        return [object()]

    monkeypatch.setattr(collection_wide_ack, "stale_for_grant", stale)
    ch = wire_join(monkeypatch, directory_row(kind="memory", join_policy="open"))
    ch.admins = ["ann"]
    out = await ns.handle_namespace_join(_join())
    assert (out.joined, out.status, out.pending_admins) == (False, "pending", ["ann"])
    assert [r["status"] for r in ch.inserted] == ["pending"]
    assert [m["requester"] for m in told] == ["alice"]
    assert "stamp" not in calls.names()


async def test_a_join_that_widens_nothing_grants_at_once_and_stamps_after_its_claim(
    monkeypatch: pytest.MonkeyPatch, calls: _Calls, told: list[dict[str, Any]]
) -> None:
    import server.identity.app.namespace_membership as ns

    async def stale(org: str, namespace: str, subjects: Any) -> list[Any]:
        return []

    monkeypatch.setattr(collection_wide_ack, "stale_for_grant", stale)
    ch = wire_join(monkeypatch, directory_row(kind="memory", join_policy="open"))
    out = await ns.handle_namespace_join(_join())
    assert (out.joined, out.status) == (True, "active")
    assert [r["status"] for r in ch.inserted] == ["active"]
    assert calls.log == [("stamp", ["alice"])] and told == []
