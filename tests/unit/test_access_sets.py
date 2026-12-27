"""The access sets of an access mirror (`server/core/vectors/index/access_sets.py`, its
writes in `server/knowledge/app/mirror_access_sets.py` and their statements in
`server/knowledge/store/access_sets.py`): the set a mirror's copy row carries, the key
ranges a reader's search reads, and the set rows a write, a list change and a sync turn
keep.

A defect these fail on: a set id that is not the one set id of `set_ids`; a copy row
outside a mirror or a shadow with a set, or a shadow's row in another set than its label
set; a shadow's ranges without set 0, or read by ranges past the cap, or several
shadows' ranges bound past a request's field limit; ranges read past the cut, past the
set cap or with no cut, or without set 0; a mirror with no set row
read by ranges; an unreadable cut that fails the search; a set row a write needs written
after its copy rows, or a fresh one written again; a list change whose copy rows stay in
the old set, or one of a changed text moved; a re-stamp that leaves set 0 behind; a set
write under the Postgres authority; an upkeep or a re-stamp whose failure fails the
write or the turn; and a scrub that keeps the person's key or drops another's.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

from server.core import ch_params, naming, set_ids
from server.core.ch import decision_settings
from server.core.retention_stamps import STAMP_COLUMNS
from server.core.vectors.index import access_sets as sets
from server.core.vectors.index.domain import copy_set_id, copy_set_id_sql
from server.erasure.store import steps_access_sets as erasure
from server.knowledge.app import mirror_access_sets as app
from server.knowledge.domain import access_list
from server.knowledge.domain.vector_copy import COPY_COLUMNS
from server.knowledge.store import access_sets as store
from server.knowledge.store import vector_copy as copy_repo

ORG = "acme"
MIRROR = "acl-0123456789abcdef01234567"
OTHER_MIRROR = "acl-89abcdef0123456789abcdef"
OWNER = "team"
SHADOW = "team~derived"
OTHER_SHADOW = "ops~derived"
CAPPED = "eng~derived"
URI = "drive:plan#src-1"


class _CH:
    """Every statement sent, with its parameters and settings; `rows` answers each read
    in order."""

    def __init__(self, *rows: list[dict[str, Any]]) -> None:
        self.rows = list(rows)
        self.sent: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []
        self.inserted: list[tuple[str, list[dict[str, Any]]]] = []

    async def query_all(
        self, sql: str, params: dict[str, Any] | None = None, *, settings: Any = None
    ) -> list[dict[str, Any]]:
        self.sent.append((sql, dict(params or {}), settings))
        return self.rows.pop(0) if self.rows else []

    async def execute(
        self, sql: str, params: dict[str, Any] | None = None, *, settings: Any = None
    ) -> int:
        self.sent.append((sql, dict(params or {}), settings))
        return 0

    async def insert(self, table: str, rows: list[dict[str, Any]], **_: Any) -> None:
        self.inserted.append((table, rows))


def _list(**access: Any) -> str:
    """A stored access list (`access_list.to_json`)."""
    return json.dumps({"unread": False, **access})


def _keys(**access: Any) -> list[str]:
    return access_list.access_keys(access_list.from_json(_list(**access)))


# --- The set id and the ranges ---


def test_the_access_set_id_is_the_one_set_id() -> None:
    assert sets.access_set_id is set_ids.set_id
    assert sets.access_set_id_sql is set_ids.set_id_sql


def test_a_copy_row_carries_its_lists_set_in_a_mirror_and_its_label_set_in_a_shadow() -> None:
    keys = _keys(emails=["ana@example.com"], owner="ana@example.com")
    assert copy_set_id(MIRROR, keys=keys) == set_ids.set_id(keys) != 0
    assert copy_set_id(MIRROR, keys=keys, label_set_id=9) == set_ids.set_id(keys)
    assert copy_set_id(MIRROR) == 0
    assert copy_set_id(SHADOW, label_set_id=9) == 9
    assert copy_set_id(SHADOW, keys=keys) == 0
    assert copy_set_id(OWNER, keys=keys, label_set_id=9) == 0


def test_the_sql_set_id_takes_the_label_set_in_a_shadow_alone() -> None:
    """The statements' form of the rule: the row's label set in a shadow, the statement's
    own rule elsewhere."""
    term = copy_set_id_sql("ns", label="label_set_id", other="7")
    assert term == f"if({naming.shadow_name_sql('ns')}, label_set_id, 7)"


def test_a_shadows_ranges_hold_set_0_and_each_readable_set() -> None:
    """Set 0 holds rows no writer stamped; a shadow past the cap, or whose sets the loader
    could not read whole, is read whole; one with no readable set is in neither."""
    readable = {SHADOW: (11, 9, 9), OTHER_SHADOW: (), CAPPED: (5,)}
    pairs, whole = sets.shadow_ranges(readable, [SHADOW, OTHER_SHADOW, CAPPED], capped={CAPPED})
    assert pairs == [(SHADOW, 0), (SHADOW, 9), (SHADOW, 11)]
    assert whole == [CAPPED]
    many = {SHADOW: tuple(range(1, sets.MAX_SET_RANGES + 2))}
    assert sets.shadow_ranges(many, [SHADOW]) == ([], [SHADOW])
    at_cap = {SHADOW: tuple(range(1, sets.MAX_SET_RANGES + 1))}
    pairs, whole = sets.shadow_ranges(at_cap, [SHADOW])
    assert (len(pairs), whole) == (sets.MAX_SET_RANGES + 1, [])


async def test_many_shadows_near_the_cap_bind_their_ranges_within_the_field_limit() -> None:
    """One shadow's ranges stop at the set cap, but several such shadows of one search
    would pass ClickHouse's field limit as one parameter: the ranges are bound over as
    many parameters as fit it, joined with OR, every pair once, and so are a mirror
    search's."""
    shadows = [naming.shadow_of(f"team-{i}") for i in range(4)]
    readable = {s: tuple(range(2**63, 2**63 + sets.MAX_SET_RANGES)) for s in shadows}
    pairs, whole = sets.shadow_ranges(readable, shadows)
    assert not whole and len(pairs) == len(shadows) * (sets.MAX_SET_RANGES + 1)
    params: dict[str, Any] = {}
    term = copy_repo.shadow_ranges_sql(pairs, [], params)
    assert len(params) > 1 and all(ch_params.fits(v) for v in params.values())
    assert sorted(p for v in params.values() for p in v) == sorted(pairs)
    assert term.count(" OR ") == len(params) - 1
    assert all(f"(namespace, set_id) IN {{{name}:" in term for name in params)

    params = {}
    assert copy_repo.shadow_ranges_sql(pairs[:3], [], params) == (
        "((namespace, set_id) IN {shadow_ranges:Array(Tuple(String, UInt64))})"
    )
    assert params == {"shadow_ranges": pairs[:3]}

    class _Reads:
        async def query_all(self, sql: str, params: dict[str, Any], **_: Any) -> list[Any]:
            self.sql, self.params = sql, params
            return []

    reads = _Reads()
    mirrors = [(MIRROR, s) for _, s in pairs]
    await copy_repo.set_candidates([], {}, ranges=mirrors, source_ids=["s"], count=5, ch=reads)  # type: ignore[arg-type]
    ranges = {k: v for k, v in reads.params.items() if k.startswith("set_ranges")}
    assert len(ranges) > 1 and all(ch_params.fits(v) for v in ranges.values())
    assert all(f"(namespace, set_id) IN {{{name}:" in reads.sql for name in ranges)


@pytest.mark.parametrize(
    ("rows", "total", "share"),
    [
        pytest.param([256], 2560, 0.2, id="one full granule and the one it may start in"),
        pytest.param([0], 2560, 0.1, id="an empty set still reads a granule"),
        pytest.param([1, 1], 256 * 100, 0.04, id="two small sets"),
        pytest.param([2560], 2560, 1.0, id="never past the whole mirror"),
        pytest.param([0], 0, 1.0, id="an empty mirror"),
    ],
)
def test_the_granule_share_of_a_readers_ranges(rows: list[int], total: int, share: float) -> None:
    assert sets.granule_share(rows, total) == pytest.approx(share)


def test_ranges_under_the_cut_read_set_zero_and_the_readers_sets() -> None:
    ranges = sets.set_ranges([(7, 256), (9, 100)], 0, 256 * 100, cut=0.25)
    assert ranges.set_ids == (0, 7, 9)
    assert not ranges.fallback
    assert ranges.granule_share == pytest.approx(5 / 100)


@pytest.mark.parametrize(
    ("matched", "unstamped", "cut"),
    [
        pytest.param([(7, 256 * 30)], 0, 0.25, id="past the share"),
        pytest.param([(7, 0)], 256 * 30, 0.25, id="set zero counts toward the share"),
        pytest.param(
            [(s, 0) for s in range(1, sets.MAX_SET_RANGES + 2)], 0, 1.0, id="past the set cap"
        ),
        pytest.param([(7, 1)], 0, None, id="an unread cut"),
    ],
)
def test_past_the_cut_the_whole_mirror_is_read(
    matched: list[tuple[int, int]], unstamped: int, cut: float | None
) -> None:
    assert sets.set_ranges(matched, unstamped, 256 * 100, cut=cut).fallback


def test_an_unreadable_cut_reads_the_whole_mirror(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sets, "settings", SimpleNamespace())
    assert sets.fallback_share() is None


async def test_a_readers_sets_are_read_once_for_every_mirror() -> None:
    ch = _CH([{"namespace": MIRROR, "sets": [(7, 256)], "unstamped": 10, "total": 256 * 100}])

    found = await sets.reader_sets(ORG, [OTHER_MIRROR, MIRROR], ["owner", "anyone"], ch=ch)

    assert found[MIRROR] == sets.SetRanges((0, 7), pytest.approx(4 / 100), False)  # type: ignore[arg-type]
    assert found[OTHER_MIRROR] is sets.WHOLE  # no set row: the whole mirror
    [(sql, params, settings)] = ch.sent
    assert params == {"org": ORG, "nss": [MIRROR, OTHER_MIRROR], "keys": ["anyone", "owner"]}
    assert settings == decision_settings()
    assert "FINAL" in sql and f"groupArrayIf({sets.MAX_SET_RANGES + 1})" in sql
    assert sets.range_pairs(found) == [(MIRROR, 0), (MIRROR, 7)]


async def test_no_mirror_reads_nothing() -> None:
    ch = _CH()
    assert await sets.reader_sets(ORG, [], ["anyone"], ch=ch) == {}
    assert ch.sent == []


# --- The set rows and the re-stamp ---


async def test_a_write_adds_the_sets_it_has_not_and_those_gone_stale() -> None:
    held = [
        {"set_id": 7, "rows": 40, "stale": False},
        {"set_id": 9, "rows": 12, "stale": True},
    ]
    ch = _CH(held)

    await store.ensure(ORG, MIRROR, {0: [], 7: ["owner"], 9: ["group"], 11: ["anyone"]}, ch=ch)

    [(table, rows)] = ch.inserted
    assert table == sets.TABLE
    assert [(r["set_id"], r["keys"], r["rows"]) for r in rows] == [
        (9, ["group"], 12),
        (11, ["anyone"], 0),
    ]
    [(_sql, params, settings)] = ch.sent
    assert params["ids"] == [7, 9, 11] and params["fresh_ns"] == store.FRESH_S * 10**9
    assert settings == decision_settings()


async def test_set_zero_alone_writes_no_set_row() -> None:
    ch = _CH()
    await store.ensure(ORG, MIRROR, {0: []}, ch=ch)
    assert ch.sent == [] and ch.inserted == []


async def test_a_restamp_copies_then_deletes_and_never_moves_a_set_onto_itself() -> None:
    ch = _CH()
    await store.restamp(ORG, MIRROR, [7], 7, [URI], ch=ch)
    await store.restamp(ORG, MIRROR, [0, 7], 9, [], ch=ch)
    assert ch.sent == []

    await store.restamp(ORG, MIRROR, [9, 0, 7], 9, [URI], ch=ch)

    assert [sql for sql, _, _ in ch.sent] == [store.RESTAMP_COPY, store.RESTAMP_DELETE]
    assert ch.sent[0][1] == {"org": ORG, "ns": MIRROR, "old": [0, 7], "new": 9, "uris": [URI]}


def test_a_restamp_copies_every_column_and_keeps_each_rows_stamps() -> None:
    columns = ", ".join((*COPY_COLUMNS, *STAMP_COLUMNS))
    assert f"INSERT INTO loom.chunk_ivf ({columns}) SELECT " in store.RESTAMP_COPY
    picked = store.RESTAMP_COPY.split(" SELECT ", 1)[1].split(" FROM ", 1)[0]
    assert picked.split(", ") == [
        "{new:UInt64}" if c == "set_id" else c for c in (*COPY_COLUMNS, *STAMP_COLUMNS)
    ]


# --- What a write, a list change and a turn keep ---


def _row(namespace: str = MIRROR, uri: str = URI) -> dict[str, Any]:
    return {"org": ORG, "namespace": namespace, "source_uri": uri}


def test_a_mirror_documents_copy_rows_take_the_set_of_its_stored_list() -> None:
    listed = _list(emails=["ana@example.com"])
    lists = {(ORG, MIRROR, URI): listed, (ORG, OWNER, URI): listed}

    found = app.copy_sets([_row(), _row(), _row(OWNER), _row(uri="drive:other#src-1")], lists)

    keys = _keys(emails=["ana@example.com"])
    assert found == {(ORG, MIRROR, URI): (set_ids.set_id(keys), keys)}


async def test_a_writes_sets_are_added_per_mirror_and_none_under_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    added: list[tuple[str, str, dict[int, list[str]]]] = []

    async def ensure(org: str, namespace: str, wanted: dict[int, list[str]]) -> None:
        added.append((org, namespace, wanted))

    monkeypatch.setattr(store, "ensure", ensure)
    monkeypatch.setattr(app.pg, "enabled", lambda: False)
    found = {
        (ORG, MIRROR, URI): (7, ["owner"]),
        (ORG, MIRROR, "drive:b#src-1"): (0, []),
        (ORG, OTHER_MIRROR, URI): (9, ["anyone"]),
    }
    await app.ensure(found)
    assert added == [(ORG, MIRROR, {7: ["owner"]}), (ORG, OTHER_MIRROR, {9: ["anyone"]})]

    added.clear()
    monkeypatch.setattr(app.pg, "enabled", lambda: True)
    await app.ensure(found)
    assert added == []


def _ctx(
    *, namespace: str = MIRROR, old: dict[str, Any], new: dict[str, Any], same_text: bool = True
) -> Any:
    def doc(access: dict[str, Any], sha: str) -> Any:
        return SimpleNamespace(access_json=_list(**access), content_sha256=sha)

    return SimpleNamespace(
        org=ORG,
        namespace=namespace,
        source_uri=URI,
        prior=doc(old, "a"),
        row=doc(new, "a" if same_text else "b"),
    )


@pytest.fixture
def restamps(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []

    async def ensure(org: str, namespace: str, wanted: dict[int, list[str]]) -> None:
        calls.append(("ensure", namespace, wanted))

    async def restamp(org: str, namespace: str, old: list[int], new: int, uris: list[str]) -> None:
        calls.append(("restamp", namespace, old, new, uris))

    monkeypatch.setattr(store, "ensure", ensure)
    monkeypatch.setattr(store, "restamp", restamp)
    monkeypatch.setattr(app.pg, "enabled", lambda: False)
    return calls


async def test_a_list_change_moves_the_kept_copy_rows_to_the_new_set(
    restamps: list[tuple[Any, ...]],
) -> None:
    old, new = {"owner": "ana@example.com"}, {"emails": ["bo@example.com"]}
    old_id, new_keys = set_ids.set_id(_keys(**old)), _keys(**new)

    await app.after_lists([_ctx(old=old, new=new)])

    assert restamps == [
        ("ensure", MIRROR, {set_ids.set_id(new_keys): new_keys}),
        ("restamp", MIRROR, sorted({0, old_id}), set_ids.set_id(new_keys), [URI]),
    ]


@pytest.mark.parametrize(
    "ctx",
    [
        pytest.param(
            _ctx(old={"owner": "a@example.com"}, new={"anyone": True}, same_text=False),
            id="new text: new chunks, written in the new set",
        ),
        pytest.param(_ctx(old={"anyone": True}, new={"anyone": True}), id="the same list"),
        pytest.param(
            _ctx(namespace=OWNER, old={"anyone": True}, new={"owner": "a@example.com"}),
            id="not a mirror",
        ),
    ],
)
async def test_no_move_without_a_new_list_over_kept_text_in_a_mirror(
    restamps: list[tuple[Any, ...]], ctx: Any
) -> None:
    await app.after_lists([ctx])
    assert restamps == []


async def test_a_failed_move_leaves_the_write_standing(
    monkeypatch: pytest.MonkeyPatch, restamps: list[tuple[Any, ...]]
) -> None:
    async def down(*_: Any, **__: Any) -> None:
        raise RuntimeError("down")

    monkeypatch.setattr(store, "restamp", down)
    await app.after_lists([_ctx(old={"anyone": True}, new={"owner": "a@example.com"})])


async def test_a_turns_upkeep_moves_drifted_rows_then_counts_the_sets(
    monkeypatch: pytest.MonkeyPatch, restamps: list[tuple[Any, ...]]
) -> None:
    async def stamp_drift(org: str, namespace: str) -> list[dict[str, Any]]:
        return [
            {"source_uri": URI, "held": 0, "want": 7, "keys": ["owner"]},
            {"source_uri": "drive:b#src-1", "held": 0, "want": 7, "keys": ["owner"]},
        ]

    async def refresh(org: str, namespace: str, *, model: str) -> None:
        restamps.append(("refresh", namespace, model))

    monkeypatch.setattr(store, "stamp_drift", stamp_drift)
    monkeypatch.setattr(store, "refresh", refresh)
    monkeypatch.setattr(app, "get_embedder", lambda: SimpleNamespace(model_name="m1"))

    await app.upkeep(ORG, MIRROR)

    assert restamps == [
        ("ensure", MIRROR, {7: ["owner"]}),
        ("restamp", MIRROR, [0], 7, [URI, "drive:b#src-1"]),
        ("refresh", MIRROR, "m1"),
    ]


async def test_an_upkeep_never_fails_the_turn_and_skips_postgres(
    monkeypatch: pytest.MonkeyPatch, restamps: list[tuple[Any, ...]]
) -> None:
    async def down(*_: Any, **__: Any) -> list[dict[str, Any]]:
        raise RuntimeError("down")

    monkeypatch.setattr(store, "stamp_drift", down)
    await app.upkeep(ORG, MIRROR)
    monkeypatch.setattr(app.pg, "enabled", lambda: True)
    await app.upkeep(ORG, MIRROR)
    assert restamps == []


# --- A user's erasure ---


def test_the_scrub_writes_each_set_again_without_the_users_address_keys() -> None:
    """The census predicate and the scrub's rewrite name the same keys: an address key
    of one of the user's spellings, and no other key."""
    assert "{spellings:Array(String)}" in erasure.ACCESS_SET_USER
    rewrite = erasure._SCRUBBED
    assert rewrite.startswith("INSERT INTO loom.vector_access_sets (org, namespace, set_id, ")
    assert "arrayFilter(k -> NOT has(arrayMap(s -> concat('e:', s), " in rewrite
    assert rewrite.endswith(f"AND {erasure.ACCESS_SET_USER}")
    keys = _keys(emails=["Ana@Example.com"], domains=["example.com"])
    assert "e:ana@example.com" in keys  # the spelling a lower-cased spelling meets


async def test_no_spelling_scrubs_nothing() -> None:
    ch = _CH()
    assert await erasure.scrub_access_sets_by_user(ORG, ["", " "], ch=ch) == 0  # type: ignore[arg-type]
    assert ch.sent == []
