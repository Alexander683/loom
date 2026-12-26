"""The SQL surface shows nothing of a row written from per-item reads, in this process over
HTTP on a server that requires a token (`per_item_writes.around_a_read`), to SQL users that
`loom sql-access` granted `eng` and the whole org.

Neither x's labelled note nor x's kept note has a row or a version in `sql_v1_memories` or
`sql_v1_memory_history`, and the ledger rows of their writes carry no key. The key x
revised into the shadow shows no version in either view, its earlier version in `eng`
included, and its revision's ledger row carries no key. The key x kept a row of beside the
shared one reads as before, as does bot w's plain write. The cases read the stored rows
from ClickHouse, so they skip under the Postgres authority, as `served` does.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from server.cli.sql_access import _login_check
from server.insights.app import sql_access
from server.insights.domain.sql_surface import Scope
from server.observability import events
from tests.integration._resources import ch_client_from_env
from tests.integration.per_item_writes import (  # noqa: F401 — fixture reuse
    ENG,
    Writes,
    around_a_read,
    labelled_reads,
    per_item,
    served,
    writes,
)

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.lite_differs(
        "SQL access runs as separate ClickHouse users, which chDB does not have"
    ),
]


def _rows(client: Any, sql: str) -> list[tuple[Any, ...]]:
    return sorted(tuple(r) for r in client.query(sql).result_rows)


@pytest.mark.parametrize("namespaces", [(ENG,), ("*",)])
async def test_the_views_show_nothing_of_a_row_written_from_per_item_reads(
    writes: Writes,  # noqa: F811
    namespaces: tuple[str, ...],
) -> None:
    w = writes.w
    await around_a_read(writes)
    await events.get_emitter().flush_now()
    user = f"it_sql_items_{uuid.uuid4().hex[:8]}"
    try:
        granted = await sql_access.grant(
            user, Scope(w.org, namespaces), login_check=_login_check, ch=w.store
        )
        reader = ch_client_from_env(username=user, password=granted.password)
        try:
            current = "SELECT namespace, memory_key, user_id FROM loom.sql_v1_memories"
            assert _rows(reader, current) == [(ENG, "beside", "-"), (ENG, "office", "-")]
            history = "SELECT namespace, memory_key, user_id, status "
            history += "FROM loom.sql_v1_memory_history"
            assert _rows(reader, history) == [
                (ENG, "beside", "-", "active"),
                (ENG, "office", "-", "active"),
            ]
            ledger = "SELECT memory_key FROM loom.sql_v1_agent_events "
            ledger += "WHERE operation = 'memory.set'"
            keys = [key for (key,) in _rows(reader, ledger)]
            # A plain write's row keeps its key unless the write was served a labelled
            # peer; a per-item write's never does.
            assert not {"labelled-note", "kept-note"} & set(keys), keys
            assert keys.count("revised") <= 1 and keys.count("beside") <= 1, keys
            assert keys.count("") >= 4, keys
        finally:
            reader.close()
    finally:
        await sql_access.revoke(user, ch=w.store)
