"""Memory webhooks leave out a derived shadow, where every row whose label carries items
is stored, in this process over HTTP on a server that requires a token
(`per_item_world`).

An admin of every namespace cannot register a webhook on `eng~derived`, a reserved name.
A write stored in the shadow raises no event, even from a registry that names the shadow,
and neither does a person's write drawn from a read of `P`: a labelled note, a note kept
for its person, a row kept beside a shared one, or a labelled revision, whose tombstone of
the key's version in `eng` raises none either. A write stored in `eng` raises its event as
before.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from server.core.webhook_secrets import webhook_secret_org_prefix
from server.memory.app import webhooks
from tests.integration.per_item_world import (  # noqa: F401 — fixture reuse
    AGENT,
    ENG,
    SHADOW,
    PerItemWorld,
    labelled_reads,
    per_item,
    served,
)
from tests.integration.per_item_writes import (  # noqa: F401 — fixture reuse
    Writes,
    around_a_read,
    writes,
)

pytestmark = pytest.mark.asyncio


async def _outbox(w: PerItemWorld, *, waiting_for: str) -> list[tuple[str, str]]:
    """The org's outbox rows, by namespace and key, once the row of `waiting_for` is in
    (an event is announced after its row is written)."""
    for _ in range(100):
        rows = await w.store.query_all(
            "SELECT namespace, memory_key FROM loom.memory_webhook_outbox"
            " WHERE org = {org:String} ORDER BY namespace, memory_key"
            " SETTINGS select_sequential_consistency = 1",
            {"org": w.org},
        )
        got = [(str(r["namespace"]), str(r["memory_key"])) for r in rows]
        if any(key == waiting_for for _, key in got):
            return got
        await asyncio.sleep(0.1)
    raise AssertionError(f"no event for {waiting_for}")


async def test_no_webhook_is_registered_on_the_shadow(
    per_item: PerItemWorld,  # noqa: F811
) -> None:
    w = per_item
    body = {
        "org": w.org,
        "namespace": SHADOW,
        "url": "https://hooks.example.com/loom",
        "secret_ref": webhook_secret_org_prefix(w.org) + "HOOK",
        "events": ["memory.written"],
    }
    sent = {"Authorization": f"Bearer {w.tokens['admin']}"}
    refused = await w.http.post("/v1/webhook.register", json=body, headers=sent)
    assert refused.status_code == 403, refused.text[:400]
    assert "reserved" in refused.json()["detail"]["message"]


async def test_a_write_stored_in_the_shadow_raises_no_event(
    per_item: PerItemWorld,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    w = per_item
    hook = (webhooks.Subscription("wh-1", frozenset({"memory.written"})),)

    async def registry() -> Any:
        return {(w.org, ENG): hook, (w.org, SHADOW): hook}

    monkeypatch.setattr(webhooks, "_fresh_hooks", registry)
    note = {"namespace": ENG, "agent": AGENT}
    shadowed = {**note, "memory_key": "budget", "value": "The budget review moves to May."}
    wrote = await w.ok("w", "memory.set", shadowed, **{"X-Loom-Run-Id": "w0"})
    assert wrote["input_namespaces"] == ["r1"], wrote
    # `labels: []`: outside its run the bot read nothing but the target.
    plain = {**note, "memory_key": "office", "value": "The office opens at eight.", "labels": []}
    assert (await w.ok("w", "memory.set", plain))["input_namespaces"] == []
    assert await _outbox(w, waiting_for="office") == [(ENG, "office")]


async def test_a_kept_row_and_a_labelled_revision_raise_no_event(
    writes: Writes,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of the writes around x's read (`around_a_read`), only the plain ones raise an event:
    none for the labelled note, the kept note or the row kept beside a shared one, and
    neither the shadow version nor the tombstone in `eng` of the labelled revision."""
    w = writes.w
    events = frozenset({"memory.written", "memory.revised", "memory.tombstoned"})
    hook = (webhooks.Subscription("wh-1", events),)

    async def registry() -> Any:
        return {(w.org, ENG): hook, (w.org, SHADOW): hook}

    monkeypatch.setattr(webhooks, "_fresh_hooks", registry)
    await around_a_read(writes)
    assert await _outbox(w, waiting_for="office") == [
        (ENG, "beside"),
        (ENG, "office"),
        (ENG, "revised"),
    ]
