"""The access sets of an access mirror on a real ClickHouse
(`server/core/vectors/index/access_sets.py`, `server/knowledge/store/access_sets.py`), and
the mirror scope of `knowledge.vector_search_set` and `knowledge.vector_search_status`
through the server.

A defect these fail on: a reader whose keys meet a set that is not among their ranges,
or one whose keys meet none that is; a ranged read that serves a copy row of a set the
reader does not hold; a moved document whose copy rows stay in their old set or are read
twice; a set count that misses its rows; a user erasure that leaves the person's key in
a set, or drops the set another reader reads; a set on the mirror scope that answers
anything but its refusal or writes a row; and a status that names the mirror itself.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from server.core.naming import new_mirror_name
from tests.integration import _in_process
from tests.integration._resources import unique_org

ANA, BO = "e:ana@example.com", "e:bo@example.com"


async def _copy_rows(org: str, mirror: str, by_uri: dict[str, int]) -> list[dict[str, Any]]:
    """One copy row of each address, in the set `by_uri` gives it, embedded by the
    deployment's embedder at the width its copy declares."""
    from server.embedding import get_embedder
    from server.knowledge.domain import vector_copy

    embedder = get_embedder()
    assert embedder.model_name.startswith("fake-"), "This test uses only fake embeddings"
    chunks = []
    for i, uri in enumerate(by_uri):
        vector = await embedder.embed(f"access set copy {uri}")
        chunks.append(
            {
                "org": org,
                "namespace": mirror,
                "source_uri": uri,
                "chunk_idx": 0,
                "doc_version": 1,
                "embedding_model": embedder.model_name,
                "embedding_dim": len(vector),
                "embedding": vector,
                "agent": "-",
                "user_id": "-",
                "session_id": "-",
                "embed_input_sha256": f"sha{i}",
                "created_at": datetime.now(UTC).replace(tzinfo=None, microsecond=0),
            }
        )
    sets = {(org, mirror, uri): set_id for uri, set_id in by_uri.items()}
    return vector_copy.copy_rows(chunks, sets=sets)


async def test_a_readers_sets_are_the_key_ranges_it_reads_and_a_move_keeps_one_copy() -> None:
    os.environ.get("LOOM_CH_HOST") or pytest.skip("LOOM_CH_HOST not set")
    from server.core.ch import get_client
    from server.core.vectors.index import access_sets
    from server.embedding import get_embedder
    from server.knowledge.store import access_sets as store
    from server.knowledge.store import vector_copy as copy_repo

    org, mirror = unique_org("access-sets"), new_mirror_name()
    ana_only, both = [ANA], [ANA, BO]
    a_id, both_id = access_sets.access_set_id(ana_only), access_sets.access_set_id(both)
    model = get_embedder().model_name
    async with _in_process.stores():
        ch = get_client()
        rows = await _copy_rows(
            org, mirror, {"doc://a#s1": a_id, "doc://b#s1": both_id, "doc://c#s1": 0}
        )
        await store.ensure(org, mirror, {a_id: ana_only, both_id: both}, ch=ch)
        await copy_repo.insert_copy_rows(rows)
        await store.refresh(org, mirror, model=model, ch=ch)

        found = await access_sets.reader_sets(org, [mirror], [BO], ch=ch)
        assert found[mirror].set_ids == (0, both_id)

        # Three rows are past any cut, so the search would read the whole mirror: the
        # ranges themselves are read here.
        where = ["org = {org:String}", "namespace IN {nss:Array(String)}"]
        params = {"org": org, "nss": [mirror], "q": await get_embedder().embed("access set")}
        read = await copy_repo.set_candidates(
            where,
            params,
            ranges=[(mirror, s) for s in found[mirror].set_ids],
            source_ids=["s1"],
            count=10,
            ch=ch,
        )
        assert sorted(r["source_uri"] for r in read) == ["doc://b#s1", "doc://c#s1"]

        # Ana's list changes to Bo's and Ana's: the copy row of `doc://a` moves.
        await store.restamp(org, mirror, [0, a_id], both_id, ["doc://a#s1"], ch=ch)
        await store.refresh(org, mirror, model=model, ch=ch)
        counted = await ch.query_all(
            "SELECT set_id, argMax(rows, version) AS rows FROM loom.vector_access_sets "
            "WHERE org = {org:String} AND namespace = {ns:String} GROUP BY set_id",
            {"org": org, "ns": mirror},
        )
        assert {int(r["set_id"]): int(r["rows"]) for r in counted}[both_id] == 2
        held = await ch.query_all(
            "SELECT set_id FROM loom.chunk_ivf WHERE org = {org:String} "
            "AND namespace = {ns:String} AND source_uri = 'doc://a#s1'",
            {"org": org, "ns": mirror},
        )
        assert [int(r["set_id"]) for r in held] == [both_id]


async def test_a_user_erasure_takes_the_users_key_off_every_set_and_keeps_the_rest() -> None:
    os.environ.get("LOOM_CH_HOST") or pytest.skip("LOOM_CH_HOST not set")
    from server.core.ch import get_client
    from server.core.vectors.index import access_sets
    from server.erasure.store import mutations
    from server.erasure.store import steps_access_sets as steps
    from server.knowledge.store import access_sets as store

    org, mirror = unique_org("access-sets-erasure"), new_mirror_name()
    both, alone = [ANA, BO], [ANA]
    both_id = access_sets.access_set_id(both)
    async with _in_process.stores():
        ch = get_client()
        await store.ensure(org, mirror, {both_id: both, access_sets.access_set_id(alone): alone})

        with mutations.saga_scope("access-sets-erasure"):
            assert await steps.scrub_access_sets_by_user(org, ["Ana@Example.com"]) == 2

        held = await ch.query_one(
            "SELECT count() AS n FROM loom.vector_access_sets WHERE org = {org:String} "
            f"AND {steps.ACCESS_SET_USER}",
            {"org": org, "spellings": ["ana@example.com"]},
        )
        assert held is not None and int(held["n"]) == 0
        assert (await access_sets.reader_sets(org, [mirror], [BO]))[mirror].set_ids == (
            0,
            both_id,
        )
        assert (await access_sets.reader_sets(org, [mirror], [ANA]))[mirror].set_ids == (0,)


async def test_the_mirror_scope_takes_no_method_and_its_status_names_no_mirror(
    control_plane_url: str, mint_test_token: Any
) -> None:
    os.environ.get("LOOM_CH_HOST") or pytest.skip("LOOM_CH_HOST not set")
    from server.knowledge.store import mirrors

    org, owner, mirror = unique_org("mirror-scope"), "team", new_mirror_name()
    async with _in_process.stores():
        await mirrors.add_mirror(org, owner, mirror)
    token = mint_test_token(org=org, namespaces=[owner], roles=["admin"])
    headers = {"Authorization": f"Bearer {token}"}
    async with httpx.AsyncClient(base_url=control_plane_url, timeout=30, headers=headers) as c:

        async def vector_set(namespace: str, method: str) -> httpx.Response:
            body = {"org": org, "namespace": namespace, "scope": "mirror", "method": method}
            return await c.post("/v1/knowledge.vector_search_set", json=body)

        for method, reason in (("hnsw", "mirror_remedy"), ("exact", "scope_not_settable")):
            refused = await vector_set(owner, method)
            assert refused.status_code == 422, refused.text[:300]
            assert refused.json()["detail"]["reason"] == reason, refused.text[:300]
        named = await vector_set(mirror, "hnsw")  # the mirror's own name is refused
        assert named.status_code == 403, named.text[:300]

        status = await c.post(
            "/v1/knowledge.vector_search_status",
            json={"org": org, "namespace": owner, "vector_class": "documents"},
        )
        assert status.status_code == 200, status.text[:300]
        [documents] = status.json()["classes"]
        row = next(s for s in documents["scopes"] if s["scope"] == "mirror")
        assert (row["configured"], row["serving"], row["reason"]) == (
            "codes_first",
            "codes_first",
            "mirror_remedy",
        )
        assert mirror not in status.text
