"""An issue thread a source worker, a mapped or table reader or a push sends as one
structured record under `MEDIA_TYPE`, composed on the server by the issue composer
(`kinds.issues.compose_issue`) as a native tracker's issue is, its field changes included,
so the text never depends on the sender's release. Pure: no I/O.

The record is JSON (docs/guides/document-worker-as-a-service.md#shapes): the issue's head
fields, its author, its body, its comments and its field changes, each person a name, an
email and whether no person writes as them. A record names no upstream user id, so its
participants carry their email and no store id, and no `uid:` speaker key is made for
them. The data owner filters authors and fields before the record leaves the sender: the
server applies only the event fold and the size bound.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Final, Literal, NamedTuple

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints
from pydantic import ValidationError as PydanticValidationError

from server.knowledge.domain.kinds.issues import (
    ComposedIssue,
    IgnoreLists,
    IssueComment,
    IssueEvent,
    IssueRecord,
    compose_issue,
)

# The media type a put, or a put_batch entry, sends an issue thread's record under.
MEDIA_TYPE: Final = "application/vnd.loom.issue-thread+json"
# The copy's `ingested_format` and its item type.
FORMAT: Final = "issue_thread"
# The word a claim answers among `server_features` once every live process composes such
# a record: a worker sends one only then.
PUT_FEATURE: Final = "issue_thread_put"
# schemas/migrations/467_issue_thread_shape_gate.sql: a put of a record is taken only
# once every live process runs it, as an older build would store the record's JSON as text.
ISSUE_THREAD_SHAPE_MIGRATION: Final = 467

# An http or https link, '' for none: the composer cites it as the turn's link.
_Url = Annotated[str, StringConstraints(max_length=2048, pattern=r"^(https?://\S+)?$")]
_Email = Annotated[str, StringConstraints(max_length=320, pattern=r"^([^@\s]+@[^@\s]+)?$")]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class ThreadPerson(_Record):
    """Who wrote a comment or made a change: a display name, an email ('' when the
    upstream has none; stored lower-cased) and whether no person writes as them."""

    name: str = Field(default="", max_length=256)
    email: _Email = ""
    non_human: bool = False


class IssueThreadComment(_Record):
    author: ThreadPerson = ThreadPerson()
    created_at: AwareDatetime
    url: _Url = ""
    body: str = ""
    hidden: bool = False


class IssueThreadEvent(_Record):
    """One field change: the field, its value before and after as shown upstream, who
    changed it, when, and its link ('' cites the issue's)."""

    field: str = Field(..., min_length=1, max_length=64)
    from_value: str = Field("", alias="from", max_length=1000)
    to_value: str = Field("", alias="to", max_length=1000)
    actor: ThreadPerson = ThreadPerson()
    at: AwareDatetime
    url: _Url = ""
    id: str = Field("", max_length=128)


class IssueThreadRecord(_Record):
    number: str = Field("", max_length=64)
    title: str = Field(..., max_length=1000)
    container_label: Literal["Repository", "Team", "Project"] = "Project"
    container: str = Field("", max_length=256)
    state: str = Field("", max_length=200)
    labels: list[Annotated[str, StringConstraints(max_length=256)]] = Field(
        default_factory=list, max_length=100
    )
    author: ThreadPerson = ThreadPerson()
    opened_at: AwareDatetime
    url: _Url = ""
    body: str = ""
    comments: list[IssueThreadComment] = Field(default_factory=list, max_length=5000)
    events: list[IssueThreadEvent] = Field(default_factory=list, max_length=20_000)


class RecordInvalid(ValueError):
    """A record the format refuses. `location` names the first field that breaks it, as a
    dotted path, never a value."""

    def __init__(self, location: str) -> None:
        super().__init__(location)
        self.location = location


def parse(text: str) -> IssueThreadRecord:
    """The record `text` holds; RecordInvalid naming the first field the format refuses."""
    try:
        return IssueThreadRecord.model_validate_json(text)
    except PydanticValidationError as e:
        first = e.errors(include_input=False, include_url=False)[0]
        raise RecordInvalid(".".join(map(str, first["loc"])) or "record") from None


def _utc(at: datetime) -> datetime:
    return at.astimezone(UTC)


def record_of(model: IssueThreadRecord) -> IssueRecord:
    """The composer's record of `model`: each person by name and lower-cased email, with no
    tracker id, and each change citing the issue's link when it names none of its own."""
    return IssueRecord(
        number=model.number,
        title=model.title,
        url=model.url,
        container_label=model.container_label,
        container=model.container,
        state=model.state,
        labels=tuple(model.labels),
        author=model.author.name,
        author_id="",
        author_non_human=model.author.non_human,
        opened_at=_utc(model.opened_at),
        body=model.body,
        comments=tuple(
            IssueComment(
                author=c.author.name,
                author_id="",
                non_human=c.author.non_human,
                created_at=_utc(c.created_at),
                url=c.url,
                body=c.body,
                hidden=c.hidden,
                author_email=c.author.email.lower(),
            )
            for c in model.comments
        ),
        events=tuple(
            IssueEvent(
                field=e.field,
                from_value=e.from_value,
                to_value=e.to_value,
                actor=e.actor.name,
                actor_id="",
                actor_non_human=e.actor.non_human,
                at=_utc(e.at),
                url=e.url or model.url,
                event_id=e.id,
                actor_email=e.actor.email.lower(),
            )
            for e in model.events
        ),
        author_email=model.author.email.lower(),
    )


class Thread(NamedTuple):
    """A record as its copy is written: the copy's title (the issue's number and title, as
    a native issue's is), the topic its turn map names (the title), when the issue was
    opened and by whom, its last time (the latest the record names, opened, a comment or
    a change), and the composed issue."""

    title: str
    topic: str
    opened_at: datetime
    author: str
    updated_at: datetime
    composed: ComposedIssue


def compose(text: str, *, events_max: int) -> Thread:
    """The record `text` holds composed as a native tracker's issue is, with no ignore
    list: the sender filtered it, and the server applies only the event fold past
    `events_max` and the size bound. RecordInvalid naming the first field the format
    refuses."""
    model = parse(text)
    composed = compose_issue(record_of(model), IgnoreLists(), events_max=events_max)
    assert composed is not None  # an empty ignore list leaves no issue out
    times = (
        model.opened_at,
        *(c.created_at for c in model.comments),
        *(e.at for e in model.events),
    )
    return Thread(
        title=f"{model.number} {model.title}".strip(),
        topic=model.title,
        opened_at=_utc(model.opened_at),
        author=model.author.name,
        updated_at=_utc(max(times)),
        composed=composed,
    )


__all__ = [
    "FORMAT",
    "ISSUE_THREAD_SHAPE_MIGRATION",
    "MEDIA_TYPE",
    "PUT_FEATURE",
    "IssueThreadComment",
    "IssueThreadEvent",
    "IssueThreadRecord",
    "RecordInvalid",
    "Thread",
    "ThreadPerson",
    "compose",
    "parse",
    "record_of",
]
