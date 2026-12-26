"""What a memory search's counts of a memory index share (`vector_index`,
`chunk_vector_index`): the time limit past which a count fails rather than stop where it
is, the `SETTINGS` clause that carries it in the statement's text, since a search's client
sends no settings of its own, and the read that sends a count.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from server.core.ch import statement_timeout
from server.core.repo_base import _default_client, _Reads
from server.core.vectors.index.domain import FILTER_COUNT_SECONDS

COUNT_TIME: Final[Mapping[str, Any]] = {
    "max_execution_time": FILTER_COUNT_SECONDS,
    "timeout_overflow_mode": "throw",
}


def settings_clause(values: Mapping[str, Any]) -> str:
    """`values` as a statement's `SETTINGS` clause."""
    return "SETTINGS " + ", ".join(f"{name} = {value!r}" for name, value in values.items())


async def count(sql: str, params: dict[str, Any], ch: _Reads | None) -> int:
    """The `n` of a count statement; 0 when it returned no row."""
    with statement_timeout(1):
        rows = await (ch or _default_client()).query_all(sql, params)
    return int(rows[0].get("n") or 0) if rows else 0
