"""A derived shadow's memories clustered within their label sets
(`server/memory/app/shadow_clusters.py`): the gate, the copy rows a write gives them,
the build's training, rewrite and recall check, the read of their clusters, a purge
request of a shadow, a user erasure that reaches one, and the sweep of a shadow's copy.

A defect these fail on: a gate that names another migration than its file; a shadow's
copy row outside its memory's label set, or another namespace's row outside set 0; a
fill that stamps no set; a shadow left out of the fact writer's `ivf` namespaces while
its target's scope `derived` is `ivf`, or taken where only a namespace's own copy is
asked for; a set trained on another set's rows, or runs of ids that overlap or leave a
gap; a row moved into another set's cluster, or a set no run holds read for a move; a
training begun while a read may route by a generation the shadow served; a build under
way that, begun again, waits for a slot of its own; a recall check whose exact side is
not the rows the label predicate gives a reader of the set, that counts the sampled row
as its own neighbour, raises the probes before the codes multiplier, reads again a set
the probes no longer widen, serves below the floor, samples again what a cut check kept
while every sampled row is live, or binds the kept keys in a form their parameter's type
does not parse; a shadow's clusters read while its scope is scanned, or by a build of
another reset; a shadow's purge request dropped, written under the shadow's own name,
written for an index whose plane builds no shadow or a target whose derived method is
not `ivf`, or a windowed one written as an immediate purge; a user erasure that resets a
shadow rather than its target, or leaves the copy rows of either or the target's build
row; and a sweep that deletes a shadow's copy while its target's scope still takes it.
"""

from __future__ import annotations

import json
import time
import types
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from server.core import naming
from server.core.vectors.index import budget, build, methods, thresholds, vector_centroids
from server.core.vectors.index import domain as vi
from server.core.vectors.index import state as index_state
from server.core.vectors.index.classes import DERIVED_SCOPE
from server.core.vectors.index.copy_fill import FILL_SET_ID
from server.erasure.app import saga_steps
from server.knowledge.app import shadow_clusters as documents_shadow_clusters
from server.knowledge.domain import shadow_clusters as domain
from server.knowledge.domain.vector_index import DOCUMENT_INDEX
from server.memory.app import shadow_clusters as app
from server.memory.app import vector_ivf_build
from server.memory.domain import vector_copy as copies
from server.memory.domain.vector_index import MEMORY_CHUNK_INDEX, MEMORY_INDEX
from server.memory.store import copy_writes
from server.memory.store import vector_copy as store
from server.settings import VECTOR_ORG_BUILDS_SETTING, settings

ROOT = Path(__file__).resolve().parents[2]
ORG, TARGET, MODEL = "acme", "team", "m"
SHADOW = naming.shadow_of(TARGET)


def _unit(*rows: Sequence[float]) -> np.ndarray:
    matrix = np.asarray(rows, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


def test_the_gate_is_the_migration_file_that_names_it() -> None:
    (path,) = (ROOT / "schemas" / "migrations").glob(f"{copies.MEMORY_SHADOW_MIGRATION}_*.sql")
    assert "MEMORY_SHADOW_MIGRATION" in path.read_text()


def _version(namespace: str, **over: Any) -> dict[str, Any]:
    """A servable `loom.memory_embeddings` row with both vectors, of label set 7."""
    row: dict[str, Any] = {
        "org": ORG,
        "namespace": namespace,
        "agent": "bot",
        "user_id": "u-1",
        "session_id": "-",
        "scope": "shared",
        "embedding_model": MODEL,
        "memory_key": "deploy_window",
        "version": 7,
        "created_at": 1,
        "embedding": [0.1, 0.2, 0.3],
        "embedding_dim": 3,
        "memory_key_embedding": [0.3, 0.2, 0.1],
        "memory_key_embedding_dim": 3,
        "status": "active",
        "memory_type": "fact",
        "tombstoned_at": None,
        "label_set_id": 7,
    }
    return {**row, **over}


def test_a_shadow_s_memory_is_copied_into_its_label_set_and_any_other_into_set_0() -> None:
    both = frozenset({(ORG, SHADOW), (ORG, TARGET)})
    rows = copies.copy_rows([_version(SHADOW), _version(TARGET)], namespaces=both, key_leg=True)
    assert [(r["namespace"], r["leg"], r["set_id"]) for r in rows] == [
        (SHADOW, "value", 7),
        (SHADOW, "key", 7),
        (TARGET, "value", 0),
        (TARGET, "key", 0),
    ]
    # A fill stamps the same set from the base row as a write does.
    for copy in (store.FACTS, store.CHUNKS):
        assert FILL_SET_ID in copy.fill
    assert "label_set_id" in FILL_SET_ID


async def test_the_fact_writer_copies_a_shadow_while_its_target_s_derived_scope_is_ivf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fact writer copies the shadow of a target whose scope `derived` is `ivf`; the
    chunk writer takes no shadow, whose chunks no build clusters."""

    async def slot_values(spec: Any, org: str) -> index_state.SlotValues:
        return index_state.SlotValues(
            {
                (TARGET, vi.METHOD): vi.IVF,
                ("ops", methods.MEMORY_SHADOW_METHOD_SLOT): vi.IVF,
                ("lab", methods.MEMORY_SHADOW_METHOD_SLOT): "exact",
            }
        )

    monkeypatch.setattr(copy_writes.index_state, "slot_values", slot_values)

    assert await copy_writes.ivf_namespaces([ORG]) == {(ORG, TARGET)}
    assert await copy_writes.ivf_namespaces([ORG], derived=True) == {
        (ORG, TARGET),
        (ORG, naming.shadow_of("ops")),
    }


def _turn(
    detail: dict[str, Any] | None = None,
    *,
    build_value: str = vi.CLUSTERING,
    slots: dict[tuple[str, str, str], dict[str, Any]] | None = None,
) -> Any:
    """A target's turn whose pass has time left, over its build row's `detail`."""
    state = vi.index_state(
        {
            "org": ORG,
            "namespace": TARGET,
            "build": build_value,
            "build_detail": json.dumps({"method": vi.IVF, "model": MODEL, **(detail or {})}),
        }
    )
    env = types.SimpleNamespace(
        kind=vector_ivf_build.FACTS,
        model=MODEL,
        dim=2,
        deadline=time.monotonic() + 600,
        spent=lambda: False,
    )
    return app._Turn(env, slots or {}, state)  # type: ignore[arg-type]


async def test_training_samples_each_set_alone_and_lays_the_runs_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build trains through the documents shadows' `train_sets` with its own copy's
    sampler: each planned set is sampled from its own key range; a set whose sample gives
    no two clusters takes none, and the next set's run starts where the last one ended."""
    rng = np.random.default_rng(1)
    centres = {4: [[1, 0], [0, 1]], 9: [[1, 1]], 11: [[-1, 0], [0, -1], [-1, -1]]}
    sampled: list[tuple[int, int]] = []

    async def sample_set(org: str, shadow: str, *, set_id: int, of: int, **_: Any) -> np.ndarray:
        assert (org, shadow) == (ORG, SHADOW)
        sampled.append((set_id, of))
        points = [np.asarray(c) + rng.normal(0, 0.01, 2) for c in centres[set_id] for _ in range(8)]
        return np.asarray(points[:1] if set_id == 9 else points, dtype=np.float32)

    monkeypatch.setattr(store, "sample_set", sample_set)
    planned = [domain.SetRun(4, 5, 6), domain.SetRun(9, 7, 8), domain.SetRun(11, 9, 11)]
    rows = {4: 400, 9: 300, 11: 600}

    async def train(planned: list[domain.SetRun], deadline: float) -> domain.Trained | None:
        return await documents_shadow_clusters.train_sets(
            ORG,
            SHADOW,
            planned,
            rows,
            model=MODEL,
            dim=2,
            generation=3,
            deadline=deadline,
            sample=store.sample_set,
        )

    trained = await train(planned, time.monotonic() + 30)

    assert trained is not None
    assert sampled == [(4, 400), (9, 300), (11, 600)]
    assert trained.runs == [domain.SetRun(4, 5, 6), domain.SetRun(11, 7, 9)]
    assert list(trained.ids) == [5, 6, 7, 8, 9] and trained.matrix.shape == (5, 2)
    # Each cluster's rows are estimated from its own set's sample.
    assert sum(trained.rows[:2]) == 400 and sum(trained.rows[2:]) == 600
    # No set's sample gives two clusters: none is trained.
    assert await train(planned[1:2], 0.0) is None


def _memory(set_id: int, key: str, vector: list[float], *, cid: int = 0) -> dict[str, Any]:
    """A copy row of the shadow as the rewrite reads it."""
    return {
        "org": ORG,
        "namespace": SHADOW,
        "embedding_model": MODEL,
        "scope": "shared",
        "set_id": set_id,
        "leg": "value",
        "agent": "bot",
        "user_id": "-",
        "session_id": "-",
        "memory_key": key,
        "version": 1,
        "cid": cid,
        "embedding": vector,
    }


async def test_the_rewrite_moves_each_set_s_rows_only_into_its_own_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A row of set 1 nearest a centroid of set 3 still takes a cluster of set 1's run:
    each set is read as its own key range and moved by its own slice of the generation."""
    t = _turn({"phase": vi.PHASE_REWRITE, "generation": 4, domain.SETS: [[1, 10, 11], [3, 12, 13]]})
    pending = {
        1: [_memory(1, "a", [0.0, 1.0]), _memory(1, "b", [1.0, 0.1], cid=8)],
        3: [_memory(3, "c", [1.0, 0.0])],
    }
    asked: list[tuple[int, tuple[int, int]]] = []
    inserted: list[dict[str, Any]] = []
    deleted: list[tuple[int, tuple[Any, ...]]] = []
    written: list[str] = []

    async def read_generation(org: str, target: str, cls: str, scope: str, **kw: Any) -> Any:
        assert (target, cls, scope, kw["generation"]) == (TARGET, "memory", DERIVED_SCOPE, 4)
        matrix = _unit([1, 0.2], [0.2, 1], [1, 0], [0, 1])
        return vector_centroids.Generation(np.arange(10, 14, dtype=np.uint32), matrix, {})

    async def rewrite_set_rows(
        org: str, shadow: str, *, set_id: int, ids: tuple[int, int], **_: Any
    ) -> list[dict[str, Any]]:
        asked.append((set_id, ids))
        rows, pending[set_id] = pending.get(set_id, []), []
        return rows

    async def held_in_range(*a: Any, **kw: Any) -> set[Any]:
        return set()

    async def insert_moved(copy: Any, moved: list[dict[str, Any]]) -> None:
        inserted.extend(moved)

    async def delete_moved(copy: Any, org: str, shadow: str, *, moved: list[Any], **_: Any) -> None:
        deleted.extend(moved)

    async def stamp_start(self: Any, value: str = vi.CLUSTERING) -> bool:
        return True

    async def write(self: Any, value: str, *stamp: str) -> str:
        written.append(value)
        return value

    monkeypatch.setattr(vector_centroids, "read_generation", read_generation)
    for name, fake in (
        ("rewrite_set_rows", rewrite_set_rows),
        ("held_in_range", held_in_range),
        ("insert_moved", insert_moved),
        ("delete_moved", delete_moved),
    ):
        monkeypatch.setattr(store, name, fake)
    monkeypatch.setattr(app._Turn, "stamp_start", stamp_start)
    monkeypatch.setattr(app._Turn, "write", write)

    assert await app._rewrite(t) is None

    assert [s for s, _ids in asked] == [1, 1, 3, 3]
    assert {s: ids for s, ids in asked} == {1: (10, 11), 3: (12, 13)}
    by_key = {r["memory_key"]: (r["set_id"], r["cid"]) for r in inserted}
    assert by_key == {"a": (1, 11), "b": (1, 10), "c": (3, 12)}
    # The former rows go by key and former cluster.
    assert sorted((cid, key[4]) for cid, key in deleted) == [(0, "a"), (0, "c"), (8, "b")]
    assert t.detail["phase"] == vi.PHASE_VERIFY and written == [vi.VERIFYING]


async def test_training_waits_while_a_read_may_route_by_a_generation_the_shadow_served() -> None:
    """A build that named no generation less than `unread_after_ms` ago trains nothing
    yet: a read that routed by the generation it served would miss a moved row."""
    named = {"value": "", "detail": {}, "age_ms": 0}
    t = _turn(
        {"phase": vi.PHASE_TRAIN},
        slots={(ORG, TARGET, methods.MEMORY_SHADOW_GENERATION_SLOT): named},
    )
    assert await app._phases(t) == vi.CLUSTERING
    assert t.detail["phase"] == vi.PHASE_TRAIN
    assert not t.unread()
    named["age_ms"] = build.unread_after_ms()
    assert t.unread()


class _Copy:
    """The shadow's copy a recall check reads: each set's sampled rows, an exact answer
    per vector, and a clustered answer that holds the exact neighbours only once the
    codes multiplier and the probed clusters reach what it `needs`."""

    def __init__(self, *, multiplier: int = 1, probes: int = 1, sampled: int = 1) -> None:
        self.multiplier, self.probes, self.sampled = multiplier, probes, sampled
        self.samples = 0
        self.live: set[store.SetKey] | None = None
        self.exact_reads: list[list[tuple[str, int]]] = []
        self.routed: list[tuple[int, int, list[tuple[str, int]], list[Any]]] = []

    def rows(self, set_id: int) -> list[tuple[store.SetKey, list[float]]]:
        return [
            ((set_id, "shared", "bot", "-", "-", f"own{set_id}-{i}", 1, "value"), [1.0, 0.0])
            for i in range(self.sampled)
        ]

    async def sample(self, org: str, shadow: str, *, set_id: int, **_: Any) -> list[Any]:
        self.samples += 1
        return self.rows(set_id)

    async def vectors(
        self, org: str, shadow: str, *, keys: Sequence[store.SetKey], **_: Any
    ) -> dict[store.SetKey, list[float]]:
        held = {key: v for s in (1, 2) for key, v in self.rows(s)}
        live = held.keys() if self.live is None else self.live
        return {k: held[k] for k in keys if k in held and k in live}

    async def candidates(
        self,
        org: str,
        *,
        scope: str,
        pairs: Sequence[tuple[str, int]] = (),
        clusters: Sequence[tuple[str, int, int]] = (),
        multiplier: float | None,
        exact: bool = False,
        **_: Any,
    ) -> list[dict[str, Any]]:
        assert scope == "shared"
        own = [
            {
                "agent": "bot",
                "user_id": "-",
                "session_id": "-",
                "memory_key": key[5],
                "distance": 0.0,
            }
            for key, _v in self.rows(1)
        ]
        near = [
            {
                "agent": "bot",
                "user_id": "-",
                "session_id": "-",
                "memory_key": f"n{i}",
                "distance": 0.1 + i / 100,
            }
            for i in range(vi.RECALL_NEIGHBOURS)
        ]
        if exact:
            self.exact_reads.append(list(pairs))
            return own + near
        probed = sum(1 for _ns, _s, c in clusters if c)
        self.routed.append((int(multiplier or 0), probed, list(pairs), list(clusters)))
        return own + (
            near if multiplier and multiplier >= self.multiplier and probed >= self.probes else []
        )


def _clusters() -> tuple[domain.ShadowClusters, list[domain.SetRun]]:
    runs = [domain.SetRun(1, 10, 13)]
    ids = np.arange(10, 14, dtype=np.uint32)
    matrix = _unit([1, 0], [0.9, 0.1], [0.1, 0.9], [0, 1])
    sizes = dict.fromkeys(range(10, 14), 10)
    return domain.ShadowClusters(5, domain.by_set(5, ids, matrix, sizes, runs)), runs


def _recall_copy(monkeypatch: pytest.MonkeyPatch, copy: _Copy) -> None:
    monkeypatch.setattr(settings, "vector_ivf_probes", 1)
    monkeypatch.setattr(settings, "vector_ivf_codes_multiplier", 25)
    monkeypatch.setattr(thresholds, "scan_rows", lambda cls: 1_000)
    monkeypatch.setattr(store, "set_recall_sample", copy.sample)
    monkeypatch.setattr(store, "set_recall_vectors", copy.vectors)
    monkeypatch.setattr(store, "shadow_candidates", copy.candidates)


@pytest.mark.parametrize(
    ("needs", "verdict", "multiplier", "probes"),
    [
        ((25, 1), vector_ivf_build.PASSED, 25, 1),
        ((vector_ivf_build.MAX_CODES_MULTIPLIER, 4), vector_ivf_build.PASSED, 100, 4),
        ((vector_ivf_build.MAX_CODES_MULTIPLIER, 99), vi.FAILED, 100, 4),
    ],
    ids=["first-read", "multiplier-then-probes", "no-wider-read"],
)
async def test_the_recall_check_raises_the_codes_multiplier_then_the_probes(
    monkeypatch: pytest.MonkeyPatch,
    needs: tuple[int, int],
    verdict: str,
    multiplier: int,
    probes: int,
) -> None:
    """The exact side reads the rows the label predicate gives a reader of the set (set 0
    and the set) at full precision; the clustered side reads set 0 whole and the set
    within its probed clusters; the sampled row is no neighbour of its own. Below the
    floor the multiplier doubles to its cap before the probes widen."""
    copy = _Copy(multiplier=needs[0], probes=needs[1])
    _recall_copy(monkeypatch, copy)
    clusters, runs = _clusters()

    checked = await app.check_recall(_turn(), clusters, runs, {1: 40}, spent=lambda: False)

    assert (checked.verdict, checked.multiplier, checked.probes) == (verdict, multiplier, probes)
    assert checked.recall == (0.0 if verdict == vi.FAILED else 1.0)
    assert copy.exact_reads == [[(SHADOW, 0), (SHADOW, 1)]]
    reads = [(m, p) for m, p, _pairs, _clusters in copy.routed]
    assert reads == sorted(reads)  # neither the multiplier nor the probes ever fall
    widened = [m for m, p in reads if p > 1]
    assert all(m == vector_ivf_build.MAX_CODES_MULTIPLIER for m in widened)
    for _m, _p, pairs, probed in copy.routed:
        assert pairs == [(SHADOW, 0)]
        assert {(ns, s) for ns, s, _c in probed} == {(SHADOW, 1)} and (SHADOW, 1, 0) in probed


async def test_the_recall_check_reads_again_only_the_sets_the_probes_widen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A doubled multiplier reads every set again; past its cap the probes double, and
    only the samples of the sets they widen are read again: a set whose every cluster is
    probed keeps the recall it measured."""
    copy = _Copy(multiplier=vector_ivf_build.MAX_CODES_MULTIPLIER, probes=4)
    _recall_copy(monkeypatch, copy)
    runs = [domain.SetRun(1, 10, 13), domain.SetRun(2, 14, 15)]
    ids = np.arange(10, 16, dtype=np.uint32)
    matrix = _unit([1, 0], [0.9, 0.1], [0.1, 0.9], [0, 1], [1, 0], [0, 1])
    sizes = dict.fromkeys(range(10, 16), 10)
    clusters = domain.ShadowClusters(5, domain.by_set(5, ids, matrix, sizes, runs))

    checked = await app.check_recall(_turn(), clusters, runs, {1: 40, 2: 40}, spent=lambda: False)

    assert (checked.verdict, checked.probes) == (vi.FAILED, 4)
    probed = {
        s: [p for _m, p, _pairs, routed in copy.routed if {r[1] for r in routed} == {s}]
        for s in (1, 2)
    }
    # Set 2's two clusters are probed whole at two probes: it is not read at four.
    assert probed == {1: [1, 1, 1, 2, 4], 2: [1, 1, 1, 2]}


async def test_a_recall_check_the_budget_cut_goes_on_from_its_kept_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A check cut after its first exact scan keeps its sample and that scan in the build
    row's detail; the next pass reads the sampled vectors again by key and scans only the
    rest. A kept key the copy holds live no more is sampled again."""
    copy = _Copy(sampled=2)
    _recall_copy(monkeypatch, copy)
    clusters, runs = _clusters()
    t = _turn()
    calls = iter([False, True])

    cut = await app.check_recall(t, clusters, runs, {1: 40}, spent=lambda: next(calls))

    assert cut.verdict == vector_ivf_build.SPENT and cut.recall is None
    kept = t.detail[app.RECALL_REFERENCE]
    assert [k[0] for k in kept["keys"]] == [1, 1] and len(kept["exact"]) == 1
    assert copy.samples == 1 and len(copy.exact_reads) == 1

    done = await app.check_recall(t, clusters, runs, {1: 40}, spent=lambda: False)

    assert done.verdict == vector_ivf_build.PASSED
    assert copy.samples == 1 and len(copy.exact_reads) == 2
    assert len(t.detail[app.RECALL_REFERENCE]["exact"]) == 2

    copy.live = {tuple(kept["keys"][0])}  # type: ignore[arg-type]
    again = await app.check_recall(t, clusters, runs, {1: 40}, spent=lambda: False)
    assert again.verdict == vector_ivf_build.PASSED
    assert copy.samples == 2 and len(copy.exact_reads) == 4


def _values(*, method: str = vi.IVF, clustered: bool = True, named: str = "") -> Any:
    """An org's state whose target's scope `derived` is `method`, its build `ready`,
    of the target's current reset or not (`clustered`), naming the generation `named`."""
    built = (TARGET, methods.MEMORY_SHADOW_BUILD_SLOT)
    return index_state.SlotValues(
        {
            (TARGET, methods.MEMORY_SHADOW_METHOD_SLOT): method,
            built: vi.READY,
            (TARGET, methods.MEMORY_SHADOW_GENERATION_SLOT): named,
        },
        clustered=[built] if clustered else [],
    )


@pytest.fixture
def generation(monkeypatch: pytest.MonkeyPatch):
    """The generation 4 of the target's scope `derived`, of set 1's run, as its
    `generation` row and the store hold it."""
    app.reset_cache()
    named = methods.generation_value(4, "ab")
    record = {domain.SETS: [[1, 10, 11]], domain.FRESH: [[1, 3]], "codes_multiplier": 40}

    async def read_slots(spec: Any, slots: Sequence[str], **_: Any) -> list[dict[str, Any]]:
        held = {
            methods.MEMORY_SHADOW_GENERATION_SLOT: {"value": named, "detail": record},
            methods.MEMORY_SHADOW_BUILD_SLOT: {"value": vi.READY, "detail": {}},
        }
        return [{"slot": slot, **held[slot]} for slot in slots]

    async def read_generation(*a: Any, **kw: Any) -> vector_centroids.Generation:
        matrix = _unit([1, 0], [0, 1])
        return vector_centroids.Generation(np.array([10, 11], np.uint32), matrix, {10: 5, 11: 5})

    monkeypatch.setattr(app.index_state, "read_slots", read_slots)
    monkeypatch.setattr(vector_centroids, "read_generation", read_generation)
    monkeypatch.setattr(settings, "vector_ivf_probes", 1)
    monkeypatch.setattr(settings, "vector_ivf_codes_multiplier", 25)
    monkeypatch.setattr(thresholds, "scan_rows", lambda cls: 1_000)
    yield named
    app.reset_cache()


async def test_a_search_routes_a_shadow_s_clustered_sets_by_its_serving_generation(
    generation: str,
) -> None:
    value = app.serving(SHADOW, _values(named=generation))
    clusters = await app.clusters_of(ORG, SHADOW, model=MODEL, value=value or "")

    assert value == generation and clusters is not None
    assert app.multiplier_of(clusters) == 40
    pairs = [(SHADOW, 0), (SHADOW, 1), (SHADOW, 2)]
    whole, probed = await app.routed(SHADOW, pairs, clusters, [1.0, 0.0])
    assert whole == [(SHADOW, 0), (SHADOW, 2)]
    assert probed == [(SHADOW, 1, 0), (SHADOW, 1, 10)]


@pytest.mark.parametrize("case", ["scan", "older_reset", "one_cluster"])
async def test_a_shadow_without_clusters_to_route_by_is_read_whole_or_scanned(
    generation: str, case: str
) -> None:
    """A shadow whose scope `derived` is a scan, or whose `ivf` build is of an older
    reset, has its memories scanned. One served as one cluster is read whole, by set."""
    values = _values(
        method="exact" if case == "scan" else vi.IVF,
        clustered=case != "older_reset",
        named="" if case == "one_cluster" else generation,
    )
    value = app.serving(SHADOW, values)

    if case == "one_cluster":
        assert value == ""
        clusters = await app.clusters_of(ORG, SHADOW, model=MODEL, value=value)
        assert clusters is None and app.multiplier_of(clusters) == 25
        pairs = [(SHADOW, 0), (SHADOW, 1)]
        assert await app.routed(SHADOW, pairs, clusters, [1.0, 0.0]) == (pairs, [])
    else:
        assert value is None
    assert app.serving(SHADOW, None) is None


class _Purges:
    """The purge statements a request writes; a read of the build unit's state finds no
    row."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, sql: str, params: Any = None, **_: Any) -> None:
        self.calls.append((sql, dict(params or {})))

    async def query_all(self, sql: str, params: Any = None, **_: Any) -> list[dict[str, Any]]:
        return []


@pytest.mark.parametrize("within", [False, True])
async def test_a_purge_of_a_shadow_is_its_build_unit_s_under_its_target(
    monkeypatch: pytest.MonkeyPatch, within: bool
) -> None:
    """No row is written under a shadow's name: the request is the shadow build's own
    `purge/memory/derived` row of the target, or its `purge_due/memory/derived` row for a
    windowed one, which its build answers once the window closes. Only while the
    target's derived method row says `ivf`, or the state is unread: no writer copies the
    shadow under another method. An index whose plane builds no shadow writes none, nor
    does any while every index is turned off."""
    monkeypatch.setattr(settings, "vector_index_memory_budget_bytes", None)
    method = {"value": vi.IVF}

    async def state(spec: Any, org: str, **_: Any) -> Any:
        if method["value"] is None:
            return None
        row = {"namespace": TARGET, "slot": methods.MEMORY_SHADOW_METHOD_SLOT, **method}
        return types.SimpleNamespace(rows=[row])

    monkeypatch.setattr(index_state, "_state", state)
    ask = index_state.request_purge_within if within else index_state.request_purge
    unit = index_state.sql(MEMORY_INDEX.shadow_unit)
    written = unit.write_purge_due if within else unit.write_purge

    ch = _Purges()
    await ask(MEMORY_INDEX, ORG, SHADOW, actor="process:test", ch=ch)  # type: ignore[arg-type]
    ((sql, params),) = ch.calls
    assert sql == written and sql != index_state.sql(MEMORY_INDEX).write_purge
    assert (params["org"], params["ns"]) == (ORG, TARGET)
    assert MEMORY_INDEX.shadow_unit.slot("purge") == f"purge/memory/{DERIVED_SCOPE}"
    assert MEMORY_INDEX.shadow_unit.slot("purge_due") == f"purge_due/memory/{DERIVED_SCOPE}"

    method["value"] = "exact"
    for spec in (MEMORY_INDEX, MEMORY_CHUNK_INDEX, DOCUMENT_INDEX):
        await ask(spec, ORG, SHADOW, actor="process:test", ch=ch)  # type: ignore[arg-type]
    assert len(ch.calls) == 1
    method["value"] = None  # an unread state writes the request
    await ask(MEMORY_INDEX, ORG, SHADOW, actor="process:test", ch=ch)  # type: ignore[arg-type]
    assert len(ch.calls) == 2
    monkeypatch.setattr(settings, "vector_index_memory_budget_bytes", 0)
    await ask(MEMORY_INDEX, ORG, SHADOW, actor="process:test", ch=ch)  # type: ignore[arg-type]
    assert len(ch.calls) == 2


async def test_a_user_erasure_resets_a_shadow_s_target_and_deletes_both_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The target holds the shadow's state and its centroids of the scope `derived`: the
    resets and the fill waits are the target's, the copy rows of the target and its
    shadow go with every memory centroid of the target, and so does the target's
    `build/memory/derived` row."""
    calls: list[tuple[Any, ...]] = []

    async def fill_wait(spec: Any, org: str, namespaces: Sequence[str] | None) -> float:
        calls.append(("wait", spec.slot("build"), None if namespaces is None else list(namespaces)))
        return 0

    async def namespaces_of_user(org: str, user_id: str) -> list[str]:
        return [SHADOW, "ops"]

    async def pending_drops(spec: Any, org: str) -> list[str]:
        return []

    async def request_reset(
        spec: Any, org: str, namespaces: Sequence[str], *a: Any, **kw: Any
    ) -> None:
        calls.append(("reset", list(namespaces), kw["drop"]))

    async def delete_memory_copies(org: str, names: Sequence[str]) -> int:
        calls.append(("delete", list(names)))
        return 3

    async def delete_index_build_row(org: str, namespaces: Sequence[str], **kw: Any) -> None:
        calls.append(("build row", list(namespaces), kw["table"], kw["slot"]))

    async def sleep(seconds: float) -> None:
        return None

    patch = monkeypatch.setattr
    patch(saga_steps.index_state, "fill_wait_seconds", fill_wait)
    patch(saga_steps.index_vector_steps, "memory_copy_namespaces_of_user", namespaces_of_user)
    patch(saga_steps.index_state, "pending_drops", pending_drops)
    patch(saga_steps.index_state, "request_reset", request_reset)
    patch(saga_steps.memory_steps, "delete_memory_copies", delete_memory_copies)
    patch(saga_steps.ledger_steps, "delete_index_build_row", delete_index_build_row)

    assert await saga_steps._step_delete_memory_copies_by_user(ORG, "u-1", sleep=sleep) == 3

    resets = [c for c in calls if c[0] == "reset"]
    assert resets == [
        ("reset", ["ops", TARGET], vi.DROP_PENDING),
        ("reset", ["ops", TARGET], vi.DROP_DONE),
    ]
    waits = [c for c in calls if c[0] == "wait" and c[2] is not None]
    assert ("wait", f"build/memory/{DERIVED_SCOPE}", ["ops", TARGET]) in waits
    # The copies go, then the targets' shadow build rows, whose recall reference holds
    # keys of the shadows' memories, before the reset that begins the builds again.
    deleted = ("delete", sorted(["ops", naming.shadow_of("ops"), TARGET, SHADOW]))
    build_row = (
        "build row",
        ["ops", TARGET],
        MEMORY_INDEX.state_table,
        f"build/memory/{DERIVED_SCOPE}",
    )
    assert calls[-3:] == [deleted, build_row, resets[1]]


@pytest.mark.parametrize(
    ("method", "age_ms", "built", "swept"),
    [
        (vi.IVF, 10**9, "", 0),  # the scope takes the copy
        ("exact", 0, "", 0),  # a writer may still copy into it
        ("exact", 10**9, vi.READY, 0),  # its build retires it
        ("exact", 10**9, "", 1),
        (None, 0, "", 1),  # the target's rows are gone
    ],
    ids=["ivf", "young", "built", "left", "no-row"],
)
async def test_the_sweep_deletes_a_shadow_s_copy_only_once_nothing_takes_it(
    monkeypatch: pytest.MonkeyPatch, method: str | None, age_ms: int, built: str, swept: int
) -> None:
    deletes: list[tuple[str, ...]] = []

    async def delete_namespace(copy: Any, org: str, namespace: str) -> None:
        deletes.append(("copy", namespace))

    async def delete_other_generations(org: str, ns: str, cls: str, scope: str, **_: Any) -> None:
        deletes.append(("centroids", ns, cls, scope))

    monkeypatch.setattr(vector_ivf_build.copy_repo, "delete_namespace", delete_namespace)
    monkeypatch.setattr(
        vector_ivf_build.vector_centroids, "delete_other_generations", delete_other_generations
    )
    rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    if method is not None:
        rows[(ORG, TARGET, methods.MEMORY_SHADOW_METHOD_SLOT)] = {"value": method, "age_ms": age_ms}
    if built:
        rows[(ORG, TARGET, methods.MEMORY_SHADOW_BUILD_SLOT)] = {"value": built, "age_ms": 0}

    got = await vector_ivf_build._sweep_shadow(
        vector_ivf_build.FACTS, ORG, SHADOW, rows, hold_ms=1_000
    )

    assert got == swept
    expected = [("copy", SHADOW), ("centroids", TARGET, "memory", DERIVED_SCOPE)]
    assert deletes == (expected if swept else [])


@pytest.mark.parametrize("under_way", [False, True])
async def test_a_build_begun_again_keeps_the_slot_it_holds(
    monkeypatch: pytest.MonkeyPatch, under_way: bool
) -> None:
    """With the org's slots taken, a new build waits `queued` behind the setting; one
    under way, begun again for a newer reset, keeps the slot it holds. The state's
    `method` is the target's own row, which says nothing of the shadow's build."""
    monkeypatch.setattr(settings, "vector_index_builds_in_flight_per_org", 1)
    monkeypatch.setattr(build, "whole_after_ms", lambda: 0)
    written: list[str] = []

    async def write(self: Any, value: str, *stamp: str) -> str:
        written.append(value)
        return value

    async def phases(t: Any) -> str:
        return "advanced"

    monkeypatch.setattr(app._Turn, "write", write)
    monkeypatch.setattr(app, "_phases", phases)
    t = _turn({"reset": 1}, build_value=vi.CLUSTERING if under_way else "")
    t.env.flights = budget.Flights()
    t.env.flights.take(ORG)
    method = {"value": vi.IVF, "age_ms": 0}
    t.slots[(ORG, TARGET, methods.MEMORY_SHADOW_METHOD_SLOT)] = method

    got = await app._begin(t)

    if under_way:
        assert (got, written) == ("advanced", [vi.CLUSTERING])
        assert t.detail["phase"] == vi.PHASE_FILL
    else:
        assert (got, written) == (vi.QUEUED, [vi.QUEUED])
        assert t.detail[vi.LIMIT] == VECTOR_ORG_BUILDS_SETTING


async def test_a_kept_reference_is_read_again_by_key_tuples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The kept keys bind as tuples, the form an `Array(Tuple(...))` parameter takes; each
    answer row comes back under its set and key."""
    key: store.SetKey = (3, "shared", "bot", "-", "-", "k", 1, "value")
    sent: list[dict[str, Any]] = []

    class _CH:
        async def query_all(self, sql: str, params: Any = None, **_: Any) -> list[dict[str, Any]]:
            sent.append(dict(params))
            row = dict(zip(("scope_name", "agent", "user_id", "session_id"), key[1:5], strict=True))
            return [
                {
                    **row,
                    "set_id": 3,
                    "memory_key": "k",
                    "version": 1,
                    "leg_name": "value",
                    "v": [1.0],
                }
            ]

    monkeypatch.setattr(store, "_default_client", _CH)

    assert await store.set_recall_vectors(ORG, SHADOW, model=MODEL, keys=[key]) == {key: [1.0]}
    assert sent[0]["keys"] == [key] and isinstance(sent[0]["keys"][0], tuple)
    assert await store.set_recall_vectors(ORG, SHADOW, model=MODEL, keys=[]) == {}
