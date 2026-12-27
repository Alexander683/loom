"""An issue thread's record (server/knowledge/domain/issue_thread.py): the format a worker,
a mapped or table reader or a push sends one issue in, its bounds, and the composer's
record of it: people by name and email, never by an upstream id."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from server.knowledge.domain import issue_thread
from server.knowledge.domain.issue_thread import RecordInvalid, compose, parse, record_of

OPENED = "2026-02-01T09:00:00+01:00"


def _record(**fields: Any) -> str:
    return json.dumps({"title": "Export fails", "opened_at": OPENED, **fields})


def _comment(name: str, email: str, at: str, body: str = "Seen it too.") -> dict[str, Any]:
    return {"author": {"name": name, "email": email}, "created_at": at, "body": body}


@pytest.mark.parametrize(
    ("fields", "where"),
    [
        ({"title": "x" * 1001}, "title"),
        ({"number": "1" * 65}, "number"),
        ({"labels": ["l"] * 101}, "labels"),
        ({"labels": ["l" * 257]}, "labels.0"),
        ({"container_label": "Board"}, "container_label"),
        ({"url": "javascript:alert(1)"}, "url"),
        ({"url": "https://tracker.example.com/" + "a" * 2048}, "url"),
        ({"author": {"name": "Ana", "email": "ana"}}, "author.email"),
        ({"author": {"name": "Ana", "id": "u-1"}}, "author.id"),
        ({"comments": [_comment("Ana", "", "2026-02-01")] * 5001}, "comments"),
        ({"comments": [{"created_at": "2026-02-01T10:00:00"}]}, "comments.0.created_at"),
        ({"events": [{"field": "", "at": OPENED}]}, "events.0.field"),
        ({"events": [{"field": "status", "at": OPENED, "from": "v" * 1001}]}, "events.0.from"),
        (
            {"events": [{"field": "status", "at": OPENED, "from_value": "Todo"}]},
            "events.0.from_value",
        ),
        ({"store_id": "u-1"}, "store_id"),
    ],
)
def test_a_record_past_its_bounds_or_with_an_unknown_key_is_refused_by_its_path(
    fields: dict[str, Any], where: str
) -> None:
    """Fails when the format takes a value past a bound, a link that is not http or https,
    a key it does not name (an upstream id above all), or refuses one without naming the
    path of the field, or names a value."""
    with pytest.raises(RecordInvalid) as refused:
        parse(_record(**fields))
    assert refused.value.location == where
    assert "x" * 20 not in str(refused.value) and "javascript" not in str(refused.value)


@pytest.mark.parametrize("text", ["", "[]", "{", '{"opened_at": "2026-02-01T09:00:00Z"}'])
def test_text_that_is_no_record_is_refused(text: str) -> None:
    with pytest.raises(RecordInvalid) as refused:
        parse(text)
    assert refused.value.location in ("record", "title")


def test_the_composer_s_record_names_people_by_name_and_lower_cased_email_alone() -> None:
    """Fails when a record's person gets an upstream id, which would key a `uid:` speaker
    no kind names, or keeps the email's case, which the person erasure does not match."""
    model = parse(
        _record(
            author={"name": "Ana Ruiz", "email": "Ana.Ruiz@Example.com"},
            url="https://tracker.example.com/ENG-7",
            comments=[_comment("Ben Ode", "BEN@example.com", "2026-02-01T10:00:00Z")],
            events=[{"field": "status", "from": "Todo", "to": "Done", "at": OPENED}],
        )
    )
    record = record_of(model)
    assert (record.author_id, record.author_email) == ("", "ana.ruiz@example.com")
    assert record.opened_at == datetime(2026, 2, 1, 8, 0, tzinfo=UTC)
    [comment] = record.comments
    assert (comment.author_id, comment.author_email) == ("", "ben@example.com")
    [event] = record.events
    # A change with no link of its own cites the issue's.
    assert (event.actor_id, event.url) == ("", "https://tracker.example.com/ENG-7")


def test_two_people_of_one_name_and_two_emails_are_two_participants() -> None:
    """Fails when the composer keys a record's participants by name where the record
    names their emails, so the words of one would be erased with the other's."""
    thread = compose(
        _record(
            author={"name": "Sam Lee", "email": "sam@example.com"},
            body="The export stops.",
            comments=[
                _comment("Sam Lee", "sam.lee@example.com", "2026-02-01T10:00:00Z"),
                _comment("Sam Lee", "SAM@example.com", "2026-02-01T11:00:00Z"),
            ],
        ),
        events_max=500,
    )
    people = thread.composed.participants
    assert [(p.email, p.store_id) for p in people] == [
        ("sam@example.com", ""),
        ("sam.lee@example.com", ""),
    ]
    assert [t.speaker_ref for t in thread.composed.turns] == [0, 1, 0]


def test_a_thread_is_titled_by_its_number_and_dated_by_its_last_activity() -> None:
    """Fails when a thread's copy is titled or timed other than a native issue's."""
    thread = compose(
        _record(
            number="ENG-7",
            comments=[_comment("Ana", "", "2026-02-03T10:00:00Z")],
            events=[{"field": "status", "at": "2026-02-02T10:00:00Z"}],
        ),
        events_max=500,
    )
    assert (thread.title, thread.topic) == ("ENG-7 Export fails", "Export fails")
    assert thread.updated_at == datetime(2026, 2, 3, 10, 0, tzinfo=UTC)
    assert compose(_record(), events_max=500).title == "Export fails"


def test_the_changes_past_the_bound_fold_into_one_line() -> None:
    """Fails when a record's changes past `events_max` are written one by one, or the fold
    is not counted."""
    events = [
        {"field": "status", "to": f"s{n}", "at": f"2026-02-0{1 + n // 10}T0{n % 10}:00:00Z"}
        for n in range(30)
    ]
    thread = compose(_record(events=events), events_max=10)
    assert thread.composed.events_folded == 20
    assert sum(t.turn_kind == "event" for t in thread.composed.turns) == 10


def test_the_gate_s_migration_is_on_disk() -> None:
    migration = Path(__file__).resolve().parents[2] / "schemas" / "migrations"
    [gate] = migration.glob(f"{issue_thread.ISSUE_THREAD_SHAPE_MIGRATION}_*.sql")
    assert "ISSUE_THREAD_SHAPE_MIGRATION" in gate.read_text()
