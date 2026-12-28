"""A typed record ends at its `valid_to`: `ttl_seconds` on `memory.record.write` stores it
as the write time plus that many seconds, and memory.record.query serves no record past it,
with no time field and at a record time, while a read about a world time inside its
interval still does. The check of the records whose writer's row the request may not read
keeps judging a record past its end. A record of a kind takes no `ttl_seconds`, and its
writes keep serving it past its `valid_to`, as the kind's reads do."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError as ModelError

from server.core import label_scope, pg
from server.core.errors import ValidationError
from server.core.past_time import record_bound_ns
from server.memory.api.models_records import (
    MemoryRecordQueryInput,
    MemoryRecordWriteInput,
    RecordPredicate,
)
from server.memory.app import records
from server.memory.domain.record_kinds import KINDS
from server.memory.store import ActiveRecord, pg_records, record_query
from tests.unit.clickhouse_local import CLICKHOUSE, ddl, run

_LABEL = label_scope.LabelScope(("notes",))
_TEN_YEARS = 3650 * 86_400
_SCHEMA_ID = "11111111-1111-1111-1111-111111111111"


def _write(**overrides: Any) -> MemoryRecordWriteInput:
    values: dict[str, Any] = {
        "org": "acme",
        "namespace": "notes",
        "schema_name": "contact",
        "memory_key": "k",
        "fields": {"name": {"value": "Ada"}},
        **overrides,
    }
    return MemoryRecordWriteInput(**values)


def _query(**overrides: Any) -> MemoryRecordQueryInput:
    return MemoryRecordQueryInput(
        **{"org": "acme", "namespace": "notes", "schema_name": "contact", **overrides}
    )


@pytest.mark.parametrize("ttl", [60, 3600, _TEN_YEARS])
def test_ttl_seconds_takes_a_minute_to_ten_years(ttl: int) -> None:
    assert _write(ttl_seconds=ttl).ttl_seconds == ttl


@pytest.mark.parametrize("ttl", [-60, 0, 59, _TEN_YEARS + 1])
def test_ttl_seconds_outside_a_minute_to_ten_years_is_refused(ttl: int) -> None:
    with pytest.raises(ModelError):
        _write(ttl_seconds=ttl)


def test_a_write_that_sends_valid_to_and_ttl_seconds_is_refused() -> None:
    """Fails when a write may send both ends: the stored one would depend on which the
    server read first."""
    with pytest.raises(ModelError, match="send valid_to or ttl_seconds, not both"):
        _write(valid_to=datetime(2030, 1, 1), ttl_seconds=60)


def _stored_end(input: MemoryRecordWriteInput, now: datetime) -> datetime | None:
    row = records._record_row(
        input,
        schema_id=_SCHEMA_ID,
        memory_key="k",
        record_id="22222222-2222-2222-2222-222222222222",
        record_json={"name": "Ada"},
        status="active",
        version=1,
        now=now,
        source_class="asserted",
    )
    end: datetime | None = row["valid_to"]
    return end


def test_the_record_written_ends_ttl_seconds_after_the_write() -> None:
    """Fails when `ttl_seconds` stores no end, or another end than the write time plus it;
    a write that sends `valid_to` stores it as sent, and one that sends neither none."""
    now = datetime(2026, 5, 1, 12, 0, 0)
    assert _stored_end(_write(ttl_seconds=90), now) == now + timedelta(seconds=90)
    sent = datetime(2027, 1, 1)
    assert _stored_end(_write(valid_to=sent), now) == sent
    assert _stored_end(_write(), now) is None


_HOLDS_NOW = "(r.valid_to IS NULL OR r.valid_to > now())"
_K = record_bound_ns(datetime(2026, 2, 1, tzinfo=UTC))


@pytest.mark.parametrize(
    "predicates", [[], [RecordPredicate(field="age", op="gt", number=3)]], ids=["scan", "join"]
)
def test_the_query_with_no_time_field_serves_no_record_past_its_valid_to(
    predicates: list[RecordPredicate],
) -> None:
    """Fails when the present-time read serves an active record whose `valid_to` has
    passed, with or without predicates."""
    sql, _params = record_query._build_record_query(_query(predicates=predicates), _LABEL)
    where = sql.split(" WHERE ", 1)[1].split(" GROUP BY ", 1)[0].split(" ORDER BY ", 1)[0]
    assert _HOLDS_NOW in where


def test_a_query_at_a_record_time_serves_no_record_ended_by_then() -> None:
    """Fails when a read at a record time judges a record's end by the present time
    instead of by that record time, or when a read about a world time judges it by
    anything but that world time."""
    sql, params = record_query._build_record_query_at(_query(), _K, None, _LABEL)
    assert "(r.valid_to IS NULL OR r.valid_to > fromUnixTimestamp64Nano(toInt64({k:UInt64})))" in (
        sql
    )
    assert _HOLDS_NOW not in sql and params["k"] == _K
    world = datetime(2026, 1, 1, tzinfo=UTC)
    sql, params = record_query._build_record_query_at(_query(), _K, world, _LABEL)
    assert "(r.valid_to IS NULL OR r.valid_to > {as_of:DateTime})" in sql
    assert "fromUnixTimestamp64Nano" not in sql and params["as_of"] == world


def _sent_to_postgres(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Each statement a Postgres read sends, answered with no rows."""
    sent: list[str] = []

    async def fetch(sql: str, *args: Any) -> list[dict[str, Any]]:
        sent.append(sql)
        return []

    monkeypatch.setattr(pg, "enabled", lambda: True)
    monkeypatch.setattr(pg, "fetch", fetch)
    return sent


_HEAD_HOLDS_NOW = "AND (r.valid_to IS NULL OR r.valid_to > now())"


async def test_under_postgres_the_head_read_serves_no_head_past_its_valid_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when the Postgres hydration of memory.record.query serves a head whose
    `valid_to` has passed: the scan tested the end before this read, on ClickHouse's
    clock."""
    sent = _sent_to_postgres(monkeypatch)
    await pg_records.heads_by_ids("acme", "notes", ["22222222-2222-2222-2222-222222222222"])
    assert _HEAD_HOLDS_NOW in sent[0]


async def test_under_postgres_a_finding_read_serves_no_head_past_its_valid_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fails when a links read or a confirmation is served a finding's head whose
    `valid_to` has passed, or when the record write that stored it no longer reads it."""
    sent = _sent_to_postgres(monkeypatch)
    refs = [("notes", "finding", "k")]
    await pg_records.scoped_heads("acme", refs, _LABEL)
    await pg_records.scoped_heads("acme", refs, _LABEL, ended=True)
    assert _HEAD_HOLDS_NOW in sent[0] and _HEAD_HOLDS_NOW not in sent[1]


@pytest.mark.parametrize("kind", sorted(KINDS))
def test_a_kind_record_takes_no_ttl_seconds(kind: str) -> None:
    """Fails when memory.record.write stores an end on a record of a kind, whose reads
    serve it whatever its end; one sent with `valid_to` is stored as before."""
    with pytest.raises(ValidationError) as refused:
        records._refuse_server_fields(_write(schema_name=kind, ttl_seconds=60))
    assert (refused.value.extra["reason"], refused.value.extra["field"]) == (
        "field_not_allowed",
        "ttl_seconds",
    )
    records._refuse_server_fields(_write(schema_name=kind, valid_to=datetime(2020, 1, 1)))


@pytest.mark.parametrize(("schema", "current"), [("contact", False), ("hypothesis", True)])
def test_a_write_is_served_a_kind_record_past_its_valid_to(schema: str, current: bool) -> None:
    """Fails when a write reads a kind's record past its `valid_to` as none, which the
    kind's reads still serve: a hypothesis would lose its stated status, an experiment its
    assessment id, and the kind op would answer that it superseded nothing. Any other
    record past its end reads as none."""
    ended = ActiveRecord(
        "22222222-2222-2222-2222-222222222222",
        None,
        "{}",
        datetime(2020, 1, 1),
        valid_to=datetime(2020, 6, 1),
    )
    served = records._current(_write(schema_name=schema), ended)
    assert served is (ended if current else None)


# ---------------------------------------------------------------- on clickhouse-local

_COLUMNS = "org, namespace, schema_name, memory_key, record_id, status, valid_at, valid_to, version"


def _rid(n: int) -> str:
    return f"00000000-0000-0000-0000-{n:012d}"


def _at(day: str) -> str:
    return f"toDateTime('{day} 00:00:00', 'UTC')"


def _values(n: int, valid_to: str, version: int = 1, valid_at: str = "NULL") -> str:
    return (
        f"('acme', 'notes', 'contact', 'k{n}', '{_rid(n)}', 'active', {valid_at}, {valid_to}, "
        f"{version})"
    )


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
def test_on_clickhouse_the_query_serves_the_records_that_have_not_ended() -> None:
    """A record with no end and one that ends in an hour are served; one that ended an
    hour ago is not."""
    rows = [
        _values(1, "NULL"),
        _values(2, "now() - INTERVAL 1 HOUR"),
        _values(3, "now() + INTERVAL 1 HOUR"),
    ]
    insert = f"INSERT INTO loom.memory_records ({_COLUMNS}) VALUES {', '.join(rows)}"
    sql, params = record_query._build_record_query(_query(), _LABEL)
    found = run([ddl("memory_records"), insert], sql, params)
    assert sorted(r["record_id"] for r in found) == [_rid(1), _rid(3)]


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
def test_on_clickhouse_a_query_at_a_record_time_serves_the_records_not_ended_then() -> None:
    """At the record time `_K` (the start of 1 February 2026), a record that ended in
    January, or at the second the record time falls in, is not served; one with no end or
    one that ended in March is."""
    version = record_bound_ns(datetime(2026, 1, 1, tzinfo=UTC))
    rows = [
        _values(1, "NULL", version),
        _values(2, _at("2026-01-15"), version),
        _values(3, _at("2026-02-01"), version),
        _values(4, _at("2026-03-01"), version),
    ]
    insert = f"INSERT INTO loom.memory_record_versions ({_COLUMNS}) VALUES {', '.join(rows)}"
    sql, params = record_query._build_record_query_at(_query(), _K, None, _LABEL)
    found = run([ddl("memory_record_versions"), insert], sql, params)
    assert sorted(r["rid"] for r in found) == [_rid(1), _rid(4)]


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
@pytest.mark.parametrize(("day", "served"), [("2026-01-15", True), ("2026-01-20", False)])
def test_on_clickhouse_a_read_about_a_world_time_inside_a_records_interval_serves_it(
    day: str, served: bool
) -> None:
    """A record that held from 10 to 20 January, ended before the record time, is served
    about a world time inside that interval and not about its end."""
    version = record_bound_ns(datetime(2026, 1, 1, tzinfo=UTC))
    row = _values(1, _at("2026-01-20"), version, valid_at=_at("2026-01-10"))
    insert = f"INSERT INTO loom.memory_record_versions ({_COLUMNS}) VALUES {row}"
    world = datetime.fromisoformat(f"{day}T00:00:00+00:00")
    sql, params = record_query._build_record_query_at(_query(), _K, world, _LABEL)
    found = run([ddl("memory_record_versions"), insert], sql, params)
    assert [r["rid"] for r in found] == ([_rid(1)] if served else [])


@pytest.mark.skipif(CLICKHOUSE is None, reason="needs the clickhouse binary")
def test_on_clickhouse_the_hidden_check_still_reads_a_record_past_its_valid_to() -> None:
    """Fails when the check of the records whose writer's memory row the request may not
    read leaves out a record past its end: memory.record.history and a read about a world
    time inside its interval still serve it, so its writer's row must still hide it."""
    rows = [_values(1, "now() - INTERVAL 1 HOUR"), _values(2, "NULL")]
    insert = f"INSERT INTO loom.memory_records ({_COLUMNS}) VALUES {', '.join(rows)}"
    params: dict[str, Any] = {"org": "acme", "ids": [_rid(1), _rid(2)]}
    sql = record_query._ACTIVE_WRITERS.replace("/*records*/", "record_id IN {ids:Array(UUID)}")
    found = run([ddl("memory_records"), insert], label_scope.fill(sql, _LABEL, params), params)
    assert sorted(r["rid"] for r in found) == [_rid(1), _rid(2)]
