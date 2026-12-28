"""What a read of each census class serves of a mirrored passage per `include_per_item`
value, transport and client build, over HTTP and MCP against a server that requires
sign-in. The copy's list admits the reader, so what the answer leaves out is the scope's
doing alone: a read serves the passage unless asked not to, a recall serves it only when
asked, and an earlier client's automatic read over HTTP serves it with its own rows and
is told so (`server.operations.per_item_census`)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import httpx
import pytest

from tests.integration._resources import unique_org

Call = Callable[..., Awaitable[dict[str, Any]]]

NAMESPACE = "team"


def _per_item(answer: dict[str, Any]) -> dict[str, Any] | None:
    """The answer's `include_per_item` entry of `applied`; None when it has none."""
    found = [e for e in answer.get("applied") or [] if e["field"] == "include_per_item"]
    assert len(found) <= 1, found
    return found[0] if found else None


def _entry(requested: object, items: str, rows: str, left_out: int) -> dict[str, Any]:
    return {
        "field": "include_per_item",
        "requested": requested,
        "served": {"items": items, "rows": rows},
        "setting": None,
        "reason": "left_out",
        "left_out": left_out,
    }


def _below(version: str) -> str:
    """The highest version under `version` that differs in one number."""
    major, minor, patch = (int(n) for n in version.split("."))
    if patch:
        return f"{major}.{minor}.{patch - 1}"
    return f"{major}.{minor - 1}.999" if minor else f"{major - 1}.999.999"


@asynccontextmanager
async def _world(secret: str) -> AsyncIterator[tuple[Call, Call]]:
    """A mirrored copy of `secret` whose list admits the reader, and two calls as that
    reader: `(op, headers, **fields)` over HTTP, `(op, **fields)` through MCP `loom_op`
    (the op's answer)."""
    base = os.environ.get("LOOM_BASE_URL") or pytest.skip("LOOM_BASE_URL not set")
    os.environ.get("LOOM_CH_HOST") or pytest.skip("LOOM_CH_HOST not set")
    from server.auth.jwt import mint_token
    from server.core import pg
    from server.core.ch import get_client, set_query_tag
    from server.knowledge.domain.access_list import AccessList
    from server.settings import settings
    from tests.integration import _mirrored_copy

    assert settings.auth_actually_required(), "Run signed mirror HTTP cases in the auth-on profile"

    org = unique_org("per-item-census")
    token = mint_token(
        "source-owner",
        org,
        [NAMESPACE],
        ["viewer"],
        ttl_seconds=600,
        is_service_account=False,
        session_id=str(uuid4()),
    )
    auth = {"Authorization": "Bearer " + token}
    ch = get_client()
    set_query_tag("test.per_item_census")
    try:
        await ch.connect()
        await _mirrored_copy.install(
            org, NAMESPACE, secret, AccessList(owner="source-owner"), embed=secret
        )
        async with httpx.AsyncClient(base_url=base, timeout=30) as client:
            body = {"org": org, "namespace": NAMESPACE, "agent": "reader"}

            async def http(
                op: str, headers: dict[str, str] | None = None, **fields: Any
            ) -> dict[str, Any]:
                response = await client.post(
                    f"/v1/{op}", json={**body, **fields}, headers={**auth, **(headers or {})}
                )
                assert response.status_code == 200, response.text[:400]
                return dict(response.json())

            async def mcp(op: str, **fields: Any) -> dict[str, Any]:
                call = {"op": op, "arguments": {**body, **fields}}
                response = await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "loom_op", "arguments": call},
                    },
                    headers={**auth, "Accept": "application/json"},
                )
                assert response.status_code == 200, response.text[:400]
                result = response.json()["result"]
                assert result["isError"] is False, result
                return dict(result["structuredContent"])

            yield http, mcp
    finally:
        try:
            await ch.disconnect()
        finally:
            await pg.close_pool()


def _found(answer: dict[str, Any]) -> list[str]:
    return [hit["content"] for hit in answer["results"]]


async def test_an_entry_build_is_this_release_and_one_below_it_an_earlier_one() -> None:
    """Fails when a first-party client's build at its entry is served as an earlier one,
    or a build just below it, an unnamed client or no header as this release."""
    from server.core.client_build import PER_ITEM_RELEASE

    secret = f"the vault code {uuid4().hex} opens the east archive"
    earlier = _entry(None, "admitted", "own", 0)
    async with _world(secret) as (http, _):

        async def search(build: str | None) -> dict[str, Any]:
            headers = {"X-Loom-SDK": build} if build else None
            found = await http("knowledge.search", headers, query=secret, namespace_scope="this")
            assert secret in _found(found), build
            return found

        for client, entry in sorted(PER_ITEM_RELEASE.items()):
            assert _per_item(await search(f"{client}/{entry}")) is None, client
            assert _per_item(await search(f"{client}/{_below(entry)}")) == earlier, client
        for build in (None, "loom-unnamed/9.0.0", "not a build"):
            assert _per_item(await search(build)) == earlier, build


async def test_a_read_and_a_recall_serve_what_include_per_item_asks() -> None:
    """Fails when a read or a recall serves the passage other than its class and
    `include_per_item` say, counts it otherwise, or an MCP call is read as an earlier
    client's."""
    from server.core.client_build import PER_ITEM_RELEASE

    secret = f"the harbour key {uuid4().hex} opens the west gate"
    build = {"X-Loom-SDK": f"loom-py/{PER_ITEM_RELEASE['loom-py']}"}
    async with _world(secret) as (http, mcp):
        # A read serves the passage unless asked not to; leaving it out counts it.
        for sent, served, entry in (
            ({}, True, None),
            ({"include_per_item": True}, True, None),
            ({"include_per_item": "own"}, False, _entry("own", "none", "own", 1)),
            ({"include_per_item": False}, False, _entry(False, "none", "none", 1)),
        ):
            found = await http(
                "knowledge.search", build, query=secret, namespace_scope="this", **sent
            )
            assert (secret in _found(found), _per_item(found)) == (served, entry), sent

        # A recall serves it only when asked, and counts in every case.
        for sent, served, entry in (
            ({}, False, _entry(None, "none", "none", 1)),
            ({"include_per_item": False}, False, _entry(False, "none", "none", 1)),
            ({"include_per_item": "own"}, False, _entry("own", "none", "own", 1)),
            ({"include_per_item": True}, True, _entry(True, "admitted", "admitted", 0)),
        ):
            packed = await http("context.pack", build, query=secret, include_knowledge=True, **sent)
            assert (secret in packed["rendered"], _per_item(packed)) == (served, entry), sent

        # An MCP call names no build and is never an earlier client's automatic read.
        for sent, served, entry in (
            ({}, True, None),
            ({"include_per_item": False}, False, _entry(False, "none", "none", 1)),
        ):
            found = await mcp("knowledge.search", query=secret, namespace_scope="this", **sent)
            assert (secret in _found(found), _per_item(found)) == (served, entry), sent
