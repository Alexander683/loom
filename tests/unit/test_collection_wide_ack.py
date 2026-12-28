"""The acknowledgement of a source read by every reader of its collection: which sources
need one, what its hash binds, how a registration stores it or its due stamp, and how a
grant that widens an acknowledged source renews it."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from server.core import governance_fields
from server.core.errors import PreconditionFailedError, ValidationError
from server.identity.app.collection_readers import Readers
from server.knowledge.app import collection_wide_ack as cwa
from server.knowledge.domain import exposure
from server.knowledge.domain import sources as domain
from server.knowledge.domain.kinds import ExposureRoot
from server.knowledge.domain.mcp_worker_source import WorkerSourceHistory
from server.knowledge.domain.sources import KnowledgeSource

_PERMS = {"document_permissions": "N"}


def _native(kind: str = "notion", **fields: Any) -> KnowledgeSource:
    return KnowledgeSource(
        org="acme",
        namespace="docs",
        name="wiki",
        kind=kind,
        source_id="s-1",
        config={},
        **{
            "items": [{"type": "page", "id": "p1", "title": "Handbook"}],
            "credential_mode": "shared",
            **fields,
        },
    )


def _assigned(**fields: Any) -> KnowledgeSource:
    history = WorkerSourceHistory("", "mcp", "{}", "[]", "{}")
    return _native(
        "mcp",
        credential_mode="worker",
        worker_subject="sa:acme:reader",
        worker_history=history,
        **fields,
    )


# -- which sources need it


def test_the_gate_constant_names_the_acknowledgement_migration() -> None:
    """Fails when the constant, the governance fields' mark and the file's number differ:
    an add would be refused, or a field journalled, before every process keeps them."""
    migrations = Path(__file__).resolve().parents[2] / "schemas" / "migrations"
    files = sorted(p.name for p in migrations.glob("*_collection_wide_ack_gate.sql"))
    assert files == [f"{exposure.COLLECTION_WIDE_ACK_MIGRATION:03d}_collection_wide_ack_gate.sql"]
    assert governance_fields._SOURCE_ACK_SINCE == exposure.COLLECTION_WIDE_ACK_MIGRATION


def test_a_collection_wide_source_with_restricting_upstream_needs_one() -> None:
    assert exposure.needs_ack(_native(), _PERMS)


def test_a_kind_meant_for_the_whole_namespace_needs_none() -> None:
    assert not exposure.needs_ack(_native(), {"document_permissions": "-"})


def test_a_per_item_or_observed_source_needs_none() -> None:
    assert not exposure.needs_ack(_native(access=domain.MIRRORED_ACCESS), _PERMS)
    assert not exposure.needs_ack(_native(access=domain.OBSERVED_ACCESS), _PERMS)


def test_a_chat_source_needs_one_only_for_private_channels_read_collection_wide() -> None:
    assert not exposure.needs_ack(_native("slack"), _PERMS)
    private = {"private_channels": {"access": "namespace"}}
    assert exposure.needs_ack(_native("slack", kind_options=private), _PERMS)


def test_a_worker_source_needs_one_when_it_declares_per_item_rights_or_carries_mail() -> None:
    assert exposure.needs_ack(_assigned(upstream_rights={"value": "per_item"}), {})
    assert not exposure.needs_ack(_assigned(upstream_rights={"value": "none"}), {})
    assert exposure.needs_ack(_assigned(upstream_rights={"value": "none"}), {}, mail=True)


def test_a_worker_source_read_collection_wide_declares_its_rights() -> None:
    assert exposure.needs_declaration(_assigned())
    assert not exposure.needs_declaration(_assigned(upstream_rights={"value": "none"}))
    assert not exposure.needs_declaration(_assigned(access=domain.MIRRORED_ACCESS))


def test_the_state_comes_from_the_stored_options() -> None:
    assert exposure.state(_assigned(), {}) == "declaration_due"
    assert exposure.state(_native(), _PERMS) == "ack_due"
    acked = _native(collection_wide_ack={"at": "2026-01-01T00:00:00+00:00", "reader_count": 3})
    assert exposure.state(acked, _PERMS) == "ok"


# -- what the hash binds


def _roots(*ids: str, items: int = 1) -> list[ExposureRoot]:
    return [ExposureRoot(i, f"Root {i}", "container", items) for i in ids]


def test_the_hash_binds_the_roots_and_the_readers_not_the_counts() -> None:
    one = exposure.stored_exposure(_roots("a", "b"), counted=4)
    more_pages = exposure.stored_exposure(_roots("a", "b", items=9), counted=40)
    other_roots = exposure.stored_exposure(_roots("a", "c"), counted=4)
    assert exposure.ack_hash(one, 3) == exposure.ack_hash(more_pages, 3)
    assert exposure.ack_hash(one, 3) != exposure.ack_hash(one, 4)
    assert exposure.ack_hash(one, 3) != exposure.ack_hash(other_roots, 3)


def test_the_item_roots_name_each_container_once() -> None:
    roots = exposure.item_roots([{"id": "a", "name": "A"}, {"id": "a"}, {"url": "u", "title": "U"}])
    assert [(r.id, r.title, r.kind) for r in roots] == [
        ("a", "A", "container"),
        ("u", "U", "container"),
    ]


def test_the_summary_keeps_the_first_roots_and_counts_the_rest() -> None:
    found = exposure.stored_exposure(_roots(*(f"r{i:02}" for i in range(25))), counted=0)
    kept = exposure.summary(found)
    assert len(kept["roots"]) == exposure.SUMMARY_ROOTS
    assert kept["more_roots"] == 5
    assert cwa.stored_summary({"exposure": kept}).roots[0].id == "r00"


def test_an_assigned_row_keeps_the_acknowledgement_in_its_options() -> None:
    row = exposure.with_ack(_assigned(), rights={"value": "none"}, due="2026-01-01T00:00:00")
    options = domain.json_object(row.worker_history.options_json)  # type: ignore[union-attr]
    assert options[domain.UPSTREAM_RIGHTS] == {"value": "none"}
    assert options[domain.ACK_DUE_AT] == "2026-01-01T00:00:00"
    cleared = exposure.with_ack(row, due="")
    assert domain.ACK_DUE_AT not in domain.json_object(cleared.worker_history.options_json)  # type: ignore[union-attr]


def test_the_access_rule_names_the_acknowledgement() -> None:
    acked = _native(collection_wide_ack={"at": "2026-01-01T00:00:00+00:00", "reader_count": 12})
    rule = domain.collection_wide(acked)
    assert (rule.reader_policy, rule.acknowledged_at, rule.reader_count) == (
        domain.POLICY_COLLECTION_WIDE,
        "2026-01-01T00:00:00+00:00",
        12,
    )
    assert domain.collection_wide(_native()).reader_count is None


# -- a registration


@pytest.fixture
def readers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The reader count the collection has, as a one-item list a test changes."""
    count = [3]

    async def read(org: str, namespace: str, *, adding: Any = ()) -> Readers:
        people = {f"p{i}@example.com" for i in range(count[0])}
        people |= {s for s in adding if "@" in s}
        return Readers(frozenset(people), False)

    monkeypatch.setattr(cwa.collection_readers, "readers", read)
    return count


def _gate(monkeypatch: pytest.MonkeyPatch, *, person: bool, keeping: bool) -> None:
    async def kept() -> bool:
        return keeping

    monkeypatch.setattr(cwa, "person_act", lambda: person)
    monkeypatch.setattr(cwa, "keeping", kept)
    monkeypatch.setattr(cwa, "acting_subject", lambda: "ana@example.com")


async def test_a_person_without_the_hash_is_refused(
    monkeypatch: pytest.MonkeyPatch, readers: list[int]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    with pytest.raises(ValidationError) as refused:
        await cwa.register(_native(), sent=None, needs=True)
    assert refused.value.extra["reason"] == "acknowledgement_required"


async def test_a_person_without_a_declaration_is_refused(
    monkeypatch: pytest.MonkeyPatch, readers: list[int]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    with pytest.raises(ValidationError) as refused:
        await cwa.register(_assigned(), sent=None, needs=False, declaration_missing=True)
    assert refused.value.extra["reason"] == "upstream_rights_missing"


async def test_a_bot_or_an_older_fleet_stores_the_source_due(
    monkeypatch: pytest.MonkeyPatch, readers: list[int]
) -> None:
    for person, keeping in ((False, True), (True, False)):
        _gate(monkeypatch, person=person, keeping=keeping)
        out = await cwa.register(_native(), sent=None, needs=True)
        assert out.src.ack_due_at and not out.src.collection_wide_ack
        assert [(a.field, a.reason) for a in out.applied] == [
            ("collection_wide_ack", "acknowledgement_due")
        ]


async def test_the_dry_runs_hash_stores_the_acknowledgement(
    monkeypatch: pytest.MonkeyPatch, readers: list[int]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    src = _native("gdrive", items=[{"type": "folder", "id": "f1", "name": "Team"}])
    sent = (await cwa.preview(src, adding=True)).ack_hash
    out = await cwa.register(src, sent=sent, needs=True)
    assert out.acknowledged and not out.applied
    assert out.src.collection_wide_ack["reader_count"] == 3
    assert out.src.collection_wide_ack["person"] == "ana@example.com"
    readers[0] = 4
    with pytest.raises(PreconditionFailedError) as changed:
        await cwa.register(src, sent=sent, needs=True)
    assert changed.value.extra["reason"] == "preview_changed"


# -- a grant


def _acked(count: int) -> KnowledgeSource:
    ack = {"at": "2026-01-01T00:00:00+00:00", "reader_count": count, "preview_sha256": "a" * 64}
    return _native("gdrive", collection_wide_ack=ack)


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch, readers: list[int]) -> list[KnowledgeSource]:
    sources = [_acked(3)]

    async def below(org: str, namespace: str) -> list[str]:
        return [namespace]

    async def active_sources_in(org: str, names: list[str]) -> list[KnowledgeSource]:
        return [s for s in sources if s.namespace in names]

    monkeypatch.setattr(cwa.collection_readers, "below", below)
    monkeypatch.setattr(cwa.store, "active_sources_in", active_sources_in)
    return sources


async def _renew(subject: str, *, dry_run: bool = False, sha: str = "") -> cwa.GrantRenewal:
    return await cwa.renew_for_grant(
        "acme", "docs", subject, "viewer", op="grants.create", dry_run=dry_run, preview_sha256=sha
    )


async def test_a_grant_that_adds_a_reader_lists_the_source(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    out = await _renew("bo@example.com", dry_run=True)
    assert out.renewal is not None
    [renewal] = out.renewal.renewals
    assert (renewal.name, renewal.reader_count, renewal.reader_count_after) == ("wiki", 3, 4)
    assert out.renewal.preview_sha256 and not out.renewal.renewals_truncated


async def test_an_agent_or_a_reader_already_counted_adds_none(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    assert await cwa.stale_for_grant("acme", "docs", ["agent:helper"]) == []
    assert await cwa.stale_for_grant("acme", "docs", ["public"]) == []
    assert await cwa.stale_for_grant("acme", "docs", ["p0@example.com"]) == []


async def test_a_grant_without_the_hash_or_from_a_bot_is_stale(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    with pytest.raises(PreconditionFailedError) as stale:
        await _renew("bo@example.com")
    assert stale.value.extra["reason"] == "acknowledgement_stale"
    assert stale.value.extra["sources"] == ["docs/wiki"]
    sha = (await _renew("bo@example.com", dry_run=True)).renewal.preview_sha256  # type: ignore[union-attr]
    _gate(monkeypatch, person=False, keeping=True)
    with pytest.raises(PreconditionFailedError) as refused:
        await _renew("bo@example.com", sha=sha)
    assert refused.value.extra["reason"] == "acknowledgement_stale"


async def test_the_confirm_renews_at_the_new_count(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)
    renewed: list[list[cwa.Stale]] = []

    async def renew(stale: list[cwa.Stale]) -> None:
        renewed.append(list(stale))

    monkeypatch.setattr(cwa, "_renew", renew)
    sha = (await _renew("bo@example.com", dry_run=True)).renewal.preview_sha256  # type: ignore[union-attr]
    out = await _renew("bo@example.com", sha=sha)
    assert [r.reader_count_after for r in out.renewed] == [4]
    assert [s.reader_count_after for s in renewed[0]] == [4]
    with pytest.raises(PreconditionFailedError) as changed:
        await _renew("bo@example.com", sha="0" * 64)
    assert changed.value.extra["reason"] == "preview_changed"


async def test_nothing_is_checked_before_the_fleet_keeps_acknowledgements(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=False, keeping=False)
    assert (await _renew("bo@example.com")).renewed == []
    assert await cwa.stamp_widened("acme", "docs", ["bo@example.com"]) == []


async def test_a_public_collection_is_widened_by_no_grant(
    monkeypatch: pytest.MonkeyPatch, held: list[KnowledgeSource]
) -> None:
    _gate(monkeypatch, person=True, keeping=True)

    async def public(org: str, namespace: str, *, adding: Any = ()) -> Readers:
        return Readers(frozenset({"a@example.com", *adding}), True)

    monkeypatch.setattr(cwa.collection_readers, "readers", public)
    assert await cwa.stale_for_grant("acme", "docs", ["group:eng", "bo@example.com"]) == []


def test_the_renewal_hash_follows_the_new_count() -> None:
    src = _acked(3)
    assert cwa.renewal_hash(cwa.Stale(src, 3, 4)) != cwa.renewal_hash(cwa.Stale(src, 3, 5))
    stale = [cwa.Stale(replace(src, name="b"), 3, 4), cwa.Stale(src, 3, 4)]
    assert cwa.grant_hash("grants.create", "acme", "docs", "Bo", "viewer", stale) == cwa.grant_hash(
        "grants.create", "acme", "docs", "bo", "viewer", stale[::-1]
    )
