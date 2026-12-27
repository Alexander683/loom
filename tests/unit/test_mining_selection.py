"""What a source's mining options pick to mine: a selection of containers by field and the
facet rules that exclude a document (`mining.not_mined_for`), how the stored options read
(`MiningOptions.parse`), how an update patches them (`merge_mining`, `mining` on
`knowledge.source.update`) and what the `decision_mining` pass skips for them. The pass
runs over the in-memory world of test_decision_mining_pass.py, the update over the source
ops' registries."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any

import pytest
from pydantic import ValidationError as InputError

from server.core.errors import BadConfigError, OverloadedError, ValidationError
from server.knowledge.api.models_sources import (
    KnowledgeSourceMiningOptions,
    KnowledgeSourceMiningSelect,
    KnowledgeSourceUpdateInput,
)
from server.knowledge.app import sources as app
from server.knowledge.domain import mining, slack
from server.knowledge.domain.source_controls import MiningOptions, merge_mining
from server.knowledge.domain.sources import MIRRORED_ACCESS, KnowledgeSource, copy_tag
from tests.unit.test_decision_mining_pass import NS as HOME
from tests.unit.test_decision_mining_pass import ORG as MINED_ORG
from tests.unit.test_decision_mining_pass import _known, _World
from tests.unit.test_decision_mining_pass import world as world  # the fixture
from tests.unit.test_knowledge_sources import ATTESTED, FOLDER, NS, ORG, _Governed, _Store
from tests.unit.test_knowledge_sources import fake as fake  # the fixture
from tests.unit.test_knowledge_sources import governed as governed  # the fixture
from tests.unit.test_source_uri_prefix import _assigned

CHANNEL = "C024BE91L"
THREAD = slack.thread_address("T0ACME001", CHANNEL, "1700000000.000100")
ISSUE_TAGS = ("team:ENG", "project:Payments", "label:bug", "label:billing")
REPO_TAGS = ("repository:acme/api", "state:open", "label:bug")


def _options(**kw: Any) -> MiningOptions:
    return MiningOptions(
        select={f: frozenset(v) for f, v in kw.pop("select", {}).items()},
        exclude=tuple((f, frozenset(v)) for f, v in kw.pop("exclude", [])),
        **kw,
    )


# --- Selection and exclusion ---


@pytest.mark.parametrize(
    ("kind", "uri", "tags", "select", "why"),
    [
        ("slack", THREAD, (), {"channels": [CHANNEL]}, ""),
        ("slack", THREAD, (), {"channels": ["C0OTHER01"]}, mining.NOT_SELECTED),
        ("linear", "linear://ENG-1", ISSUE_TAGS, {"projects": ["Payments"]}, ""),
        ("linear", "linear://ENG-1", ISSUE_TAGS, {"projects": ["payments"]}, mining.NOT_SELECTED),
        ("linear", "linear://ENG-1", ISSUE_TAGS, {"labels": ["feature", "billing"]}, ""),
        (
            "linear",
            "linear://ENG-1",
            ISSUE_TAGS,
            {"projects": ["Payments"], "labels": ["feature"]},
            mining.NOT_SELECTED,
        ),
        ("github", "github://acme/api/issues/1", REPO_TAGS, {"projects": ["acme/api"]}, ""),
        ("github", "github://acme/api/issues/1", REPO_TAGS, {"labels": ["bug"]}, ""),
        # A field the kind does not record matches no document: the update refuses it.
        ("linear", "linear://ENG-1", ISSUE_TAGS, {"channels": [CHANNEL]}, mining.NOT_SELECTED),
    ],
    ids=[
        "channel",
        "other-channel",
        "project",
        "project-matched-exactly",
        "any-label",
        "every-field",
        "repository",
        "github-label",
        "field-not-recorded",
    ],
)
def test_a_selection_mines_a_document_in_one_container_of_every_field_named(
    kind: str, uri: str, tags: tuple[str, ...], select: dict[str, list[str]], why: str
) -> None:
    assert mining.not_mined_for(_options(select=select), kind, uri, tags, {}) == why


def test_no_option_mines_every_document() -> None:
    assert mining.not_mined_for(MiningOptions(), "linear", "linear://ENG-1", ISSUE_TAGS, {}) == ""


def test_a_facet_rule_excludes_the_documents_holding_one_of_its_values_alone() -> None:
    options = _options(exclude=[("status", ["draft", "wip"]), ("area", ["legal"])])

    def why(facets: dict[str, list[str]]) -> str:
        return mining.not_mined_for(options, "gdrive", "gdrive://f1", (), facets)

    assert why({"status": ["wip"]}) == mining.EXCLUDED
    assert why({"status": ["final"], "area": ["legal", "sales"]}) == mining.EXCLUDED
    assert why({"status": ["final"], "area": ["sales"]}) == ""
    assert why({}) == ""


def test_the_selectable_fields_are_those_a_native_kind_records() -> None:
    def fields(kind: str) -> frozenset[str]:
        return mining.select_fields(
            KnowledgeSource(org=ORG, namespace=NS, name="s", kind=kind, source_id="id-s")
        )

    assert fields("slack") == {"channels"}
    assert fields("linear") == fields("github") == {"projects", "labels"}
    assert fields("gdrive") == frozenset()
    assert mining.select_fields(_assigned()) == frozenset()


# --- The stored options ---


def test_the_stored_options_read_leniently() -> None:
    stored = {
        "mine_decisions": True,
        "daily_budget_usd": 2.5,
        "quiet_period_s": 60,
        "select": {"channels": [CHANNEL]},
        "exclude": [{"facet": "status", "values": ["draft"]}],
    }
    parsed = MiningOptions.parse(json.dumps(stored))
    assert parsed == _options(
        daily_budget_usd=2.5,
        quiet_period_s=60,
        select={"channels": [CHANNEL]},
        exclude=[("status", ["draft"])],
    )
    assert (parsed.budget_usd(25.0), MiningOptions().budget_usd(25.0)) == (2.5, 25.0)
    assert MiningOptions.parse('{"daily_budget_usd": 0}').budget_usd(25.0) == 0.0
    # What no update writes reads as unset, and the source mines as by default.
    odd = {
        "daily_budget_usd": -1,
        "quiet_period_s": True,
        "select": {"channels": [], "labels": [3]},
        "exclude": [{"facet": 3, "values": ["x"]}, {"facet": "status", "values": []}],
    }
    assert MiningOptions.parse(json.dumps(odd)) == MiningOptions()
    assert MiningOptions.parse("") == MiningOptions.parse("not json") == MiningOptions()


def test_an_update_of_one_option_keeps_the_others() -> None:
    stored = {
        "mine_decisions": True,
        "daily_budget_usd": 5.0,
        "select": {"channels": [CHANNEL]},
        "exclude": [{"facet": "status", "values": ["draft"]}],
        "later_build_key": 1,
    }
    assert merge_mining(stored, {"daily_budget_usd": 10.0}, []) == {
        **stored,
        "daily_budget_usd": 10.0,
    }
    # A reset budget reads as the deployment's.
    reset = merge_mining(stored, {}, ["daily_budget_usd"])
    assert "daily_budget_usd" not in reset and reset["select"] == stored["select"]
    assert MiningOptions.parse(json.dumps(reset)).budget_usd(25.0) == 25.0
    cleared = merge_mining(stored, {}, ["exclude"])
    assert MiningOptions.parse(json.dumps(cleared)).exclude == ()
    assert cleared["mine_decisions"] is True and cleared["later_build_key"] == 1
    # A list sent replaces the stored one whole.
    widened = merge_mining(stored, {"select": {"projects": ["Payments"]}}, [])
    assert widened["select"] == {"projects": ["Payments"]}


def test_a_field_both_sent_and_reset_is_refused() -> None:
    with pytest.raises(ValidationError) as refused:
        merge_mining({}, {"select": {"channels": [CHANNEL]}}, ["select", "exclude"])
    assert refused.value.extra["reason"] == "mining_reset_conflict"


# --- The wire model ---


def test_an_empty_exclusion_list_is_refused_with_the_reset_hint() -> None:
    with pytest.raises(InputError) as refused:
        KnowledgeSourceMiningOptions(exclude=[])
    assert 'send reset: ["exclude"] to clear the exclusions' in str(refused.value)


def test_a_selection_names_a_known_field_with_values() -> None:
    with pytest.raises(InputError, match="select names at least one field"):
        KnowledgeSourceMiningSelect()
    with pytest.raises(InputError, match="mailboxes"):
        KnowledgeSourceMiningSelect(mailboxes=["support@example.com"])  # type: ignore[call-arg]
    with pytest.raises(InputError):
        KnowledgeSourceMiningSelect(channels=[])


@pytest.mark.parametrize("usd", [-0.01, 100_000.01])
def test_a_budget_outside_its_bounds_is_refused(usd: float) -> None:
    with pytest.raises(InputError):
        KnowledgeSourceMiningOptions(daily_budget_usd=usd)


def test_what_an_update_sends_leaves_out_the_reset_and_the_unset_fields() -> None:
    sent = KnowledgeSourceMiningOptions(
        daily_budget_usd=5, select={"labels": ["bug"]}, reset=["exclude"]
    )
    assert sent.sent() == {"daily_budget_usd": 5.0, "select": {"labels": ["bug"]}}


# --- knowledge.source.update ---


def _native(fake: _Store, **kw: Any) -> KnowledgeSource:
    """A stored Drive source with a terms attestation: not rolling, so it mines."""
    config = {"folder_ids": [FOLDER]}
    src = KnowledgeSource(
        org=ORG,
        namespace=NS,
        name="design-decks",
        kind="gdrive",
        source_id="id-design-decks",
        config=config,
        kind_options=ATTESTED,
        **kw,
    )
    fake.rows[(ORG, NS, src.name)] = src
    return src


def _set(src: KnowledgeSource, **kw: Any) -> Any:
    body = KnowledgeSourceUpdateInput(org=src.org, namespace=src.namespace, name=src.name, **kw)
    return asyncio.run(app.handle_knowledge_source_update(body))


@pytest.fixture
def reopened(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def reopen(org: str, source_id: str, reasons: Any, version: int, **_: Any) -> None:
        calls.append((org, source_id, tuple(reasons)))

    monkeypatch.setattr(app.mining_store, "reopen", reopen)
    return calls


def test_an_update_patches_the_stored_options(
    fake: _Store, governed: _Governed, reopened: list[tuple[Any, ...]]
) -> None:
    """Fails when an update of one option drops another, when a value the source holds is
    written again, or when a changed exclusion leaves the documents it skipped skipped."""
    src = _native(fake)

    def stored() -> dict[str, Any]:
        return json.loads(governed.controls[src.name]["mining_json"])

    _set(src, mining={"daily_budget_usd": 5})
    assert stored() == {"daily_budget_usd": 5.0} and reopened == []
    rules = [{"facet": "status", "values": ["draft"]}]
    _set(src, mining={"quiet_period_s": 600, "exclude": rules})
    assert stored() == {"daily_budget_usd": 5.0, "quiet_period_s": 600, "exclude": rules}
    assert reopened == [(ORG, src.source_id, (mining.NOT_SELECTED, mining.EXCLUDED))]
    written = governed.count_of("insert controls")
    _set(src, mining={"daily_budget_usd": 5})  # held already: nothing is written
    assert governed.count_of("insert controls") == written
    _set(src, mining={"reset": ["daily_budget_usd", "exclude"]})
    assert stored() == {"quiet_period_s": 600}
    assert len(reopened) == 2
    # The registration is not rewritten: a native source's switch stays on its row.
    assert fake.rows[(ORG, NS, src.name)] is src


def test_mining_is_its_own_change(fake: _Store, governed: _Governed) -> None:
    src = _native(fake)
    with pytest.raises(ValidationError) as refused:
        _set(src, mining={"daily_budget_usd": 5}, mine_decisions=False)
    assert refused.value.extra["reason"] == "mining_alone"
    with pytest.raises(ValidationError) as refused:
        _set(src, mining={"daily_budget_usd": 5}, add_items=[{"type": "folder", "id": "2Qr"}])
    assert refused.value.extra["reason"] == "mining_alone"
    assert src.name not in governed.controls


def test_a_selection_field_the_source_does_not_record_is_refused(
    fake: _Store, governed: _Governed
) -> None:
    src = _native(fake)
    with pytest.raises(ValidationError) as refused:
        _set(src, mining={"select": {"channels": [CHANNEL]}})
    assert refused.value.extra["reason"] == "mining_select_field"
    assert refused.value.extra["fields"] == ["mining.select.channels"]
    assert src.name not in governed.controls


def test_mining_options_wait_for_every_process(
    fake: _Store, governed: _Governed, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when options are written before every process mines within them, or when an
    assigned source's switch alone waits for that build too."""
    from server.auth import machines

    async def fleet_at(client: Any, migration: int) -> bool:
        return migration != mining.MINING_SPEND_MIGRATION

    monkeypatch.setattr(machines, "fleet_at", fleet_at)
    src = _native(fake)
    with pytest.raises(OverloadedError):
        _set(src, mining={"daily_budget_usd": 5})
    assert src.name not in governed.controls
    assigned = _assigned()
    fake.rows[(assigned.org, assigned.namespace, assigned.name)] = assigned
    _set(assigned, mine_decisions=True)
    assert json.loads(governed.controls[assigned.name]["mining_json"]) == {
        "default_reason": "set_by_admin",
        "mine_decisions": True,
    }


def test_a_source_that_never_mines_takes_no_mining_options(
    fake: _Store, governed: _Governed
) -> None:
    # Kept in the namespace's mirror: shown to no reader of the namespace as a whole.
    mirrored = dataclasses.replace(_native(fake), access=MIRRORED_ACCESS)
    fake.rows[(ORG, NS, mirrored.name)] = mirrored
    with pytest.raises(BadConfigError):
        _set(mirrored, mining={"daily_budget_usd": 5})


def test_an_assigned_source_sets_its_switch_and_options_together(
    fake: _Store, governed: _Governed, reopened: list[tuple[Any, ...]]
) -> None:
    src = _assigned()
    fake.rows[(src.org, src.namespace, src.name)] = src
    _set(src, mine_decisions=True, mining={"daily_budget_usd": 2})
    assert json.loads(governed.controls[src.name]["mining_json"]) == {
        "default_reason": "set_by_admin",
        "mine_decisions": True,
        "daily_budget_usd": 2.0,
    }
    # Its documents record no container a selection could name.
    with pytest.raises(ValidationError) as refused:
        _set(src, mining={"select": {"labels": ["bug"]}})
    assert refused.value.extra["reason"] == "mining_select_field"


# --- The pass ---


def _issues() -> KnowledgeSource:
    return KnowledgeSource(
        org=MINED_ORG,
        namespace=HOME,
        name="issues",
        kind="linear",
        source_id="00000000-0000-4000-8000-0000000000e1",
    )


def test_a_pass_skips_what_the_selection_leaves_out_and_mines_it_once_widened(
    world: _World,
) -> None:
    """Fails when a document outside the selection is mined, or when a document the old
    selection skipped stays skipped once a wider one reopens it."""
    src = _issues()
    world.sources = [src]
    world.controls_of(src, '{"select": {"projects": ["Payments"]}}')
    _known(world)
    world.write("i1", src=src, tags=[copy_tag(src), "project:Payments"])
    world.write("i2", src=src, tags=[copy_tag(src), "project:Search"])
    result = world.run()
    assert world.uris_mined() == ["i1"] and result.left_out == 1
    left = world.table.of("i2", src.source_id)
    assert (left.state, left.reason) == ("skipped", mining.NOT_SELECTED)
    # Widened: the update reopens the skipped rows, and the next pass mines them.
    world.controls_of(src, '{"select": {"projects": ["Payments", "Search"]}}')
    asyncio.run(
        app.mining_store.reopen(MINED_ORG, src.source_id, (mining.NOT_SELECTED, mining.EXCLUDED), 1)
    )
    world.run()
    assert world.uris_mined() == ["i1", "i2"]


def test_a_pass_skips_a_document_a_facet_rule_excludes_and_mines_the_others(
    world: _World,
) -> None:
    src = world.sources[0]
    world.controls_of(src, '{"exclude": [{"facet": "status", "values": ["draft"]}]}')
    _known(world)
    for uri, status in [("d1", "draft"), ("d2", "final"), ("d3", "")]:
        world.write(uri)
        if status:
            world.facets[(HOME, uri)] = {"status": [status]}
    result = world.run()
    assert sorted(world.uris_mined()) == ["d2", "d3"] and result.left_out == 1
    skipped = world.table.of("d1")
    assert (skipped.state, skipped.reason, skipped.tries) == ("skipped", mining.EXCLUDED, 0)
    # One read of the facet the rule names, for the chosen documents.
    assert world.facet_reads == ["status"]
