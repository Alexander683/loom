"""The statements of a content shard's code rows, centres and bitmaps
(server/knowledge/store/vector_codes.py), without a server: the read of the vectors a batch
codes again is a read by key, content version first, with the keyed-read settings, and the
reads of the centres keep the defaults; a bitmap rebuild recomputes each row it deletes
from the groups the namespace keeps, as a batch writes them.
tests/integration/test_content_writers_pg.py runs them on ClickHouse."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import numpy as np

from server.knowledge.domain import access_groups as groups
from server.knowledge.domain.access_groups import (
    NIL_SOURCE,
    PRINCIPAL_ALL,
    PRINCIPAL_NAMESPACE,
    BitmapRow,
    Member,
)
from server.knowledge.store import vector_codes as store

SRC = UUID("22222222-2222-4222-8222-222222222222")
ANA, BOB = b"a" * 16, b"b" * 16


class _Client:
    """A shard client that records each statement and its settings."""

    def __init__(self, answers: dict[str, list[dict[str, Any]]] | None = None) -> None:
        self.sent: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []
        self.answers = answers or {}

    async def query_all(
        self, sql: str, params: dict[str, Any], settings: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        self.sent.append((sql, params, settings))
        marker = sql.split("*/")[0]
        return next((rows for m, rows in self.answers.items() if m in marker), [])


async def test_the_vectors_a_batch_codes_again_are_read_by_key_with_the_keyed_settings() -> None:
    row = {
        "doc_key_hex": "0a" * 16,
        "content_version": 5,
        "chunk": 2,
        "model": "m",
        "vector": [1, -1],
    }
    client = _Client({"vectors_to_code": [row]})
    found = await store.vectors_of(client, 7, 9, {(b"\x0a" * 16, 5)}, ["m"])  # type: ignore[arg-type]
    [chunk] = found
    assert (chunk.doc_key, chunk.content_version, chunk.chunk, chunk.model) == (
        b"\x0a" * 16,
        5,
        2,
        "m",
    )
    assert chunk.values.dtype == np.int8 and chunk.values.tolist() == [1, -1]
    [(sql, params, settings)] = client.sent
    assert settings == store.KEYED_READ
    # `vectors`' key leads with the content version: the statement names it first.
    where = sql.split("WHERE", 1)[1]
    assert where.index("content_version IN") < where.index("org_id")
    assert params["versions"] == [5] and params["keys"] == [(b"\x0a" * 16, 5)]


async def test_the_centre_reads_keep_the_default_settings() -> None:
    client = _Client({"vector_centres": [{"list": 1 << 24, "centre": [1, 2], "scale": 0.5}]})
    await store.generations(client, 7, 9)  # type: ignore[arg-type]
    centres = await store.centres(client, 7, 9, "m", 1)  # type: ignore[arg-type]
    assert centres.vectors.tolist() == [[0.5, 1.0]]
    assert [s for _, _, s in client.sent] == [None, None]


def _group(gid: bytes, index: int, *, source: UUID = SRC, wide: bool = False) -> dict[str, Any]:
    return {
        "group_hex": gid.hex(),
        "group_index": index,
        "source_id": str(source),
        "namespace_wide": int(wide),
    }


def test_a_rebuilt_row_holds_the_kept_groups_of_its_principal_and_source() -> None:
    one, two, wide = b"\x01" * 16, b"\x02" * 16, b"\x03" * 16
    holders = {
        (ANA, NIL_SOURCE),
        (BOB, SRC),
        (PRINCIPAL_NAMESPACE, SRC),
        (PRINCIPAL_ALL, SRC),
        # Its only group was deleted: it is deleted and gets no row.
        (b"c" * 16, NIL_SOURCE),
    }
    kept = [_group(one, 4), _group(two, 5), _group(wide, 6, wide=True)]
    members = {one: [Member(ANA)], two: [Member(ANA), Member(BOB, fetch_only=True)]}
    rows = store._rebuilt(holders, kept, members, {4: 10, 5: 1, 6: 100, 9: 7})
    assert sorted(rows) == sorted(
        [
            BitmapRow(ANA, NIL_SOURCE, (4, 5), 11),
            BitmapRow(BOB, SRC, (5,), 1),
            BitmapRow(PRINCIPAL_NAMESPACE, SRC, (6,), 100),
            BitmapRow(PRINCIPAL_ALL, SRC, (4, 5, 6), 111),
        ]
    )
    # A row no holder names is never written, whatever the groups name.
    assert store._rebuilt({(ANA, NIL_SOURCE)}, kept, members, {}) == [
        BitmapRow(ANA, NIL_SOURCE, (4, 5), 0)
    ]


def test_a_bitmap_row_is_inserted_as_plain_indexes() -> None:
    row = store.bitmap_row(7, 9, BitmapRow(ANA, NIL_SOURCE, (4, 5), 3))
    assert row == {
        "org_id": 7,
        "ns_id": 9,
        "principal": ANA,
        "source": NIL_SOURCE,
        "indexes": [4, 5],
        "row_count": 3,
    }
    assert groups.bitmap_rows([], {}) == []
