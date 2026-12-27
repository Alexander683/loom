"""An email thread a source worker, a mapped or table reader or a push sends as one
structured record under `MEDIA_TYPE`, composed on the server by the mail composer
(`kinds.mail`) as every mail engine's thread is, so the text never depends on the
sender's release. Pure: no I/O.

The record is JSON (docs/guides/document-worker-as-a-service.md#shapes): the mailbox the
thread was read from, the upstream's conversation id, and the thread's messages, each
with its reply headers, sender, visible recipients, time, plain-text body, the headers
that mark automated mail and its attachments' names and sizes. A record is one thread
whatever its reply headers say: its messages are one conversation, the record's id or
else the document's. A thread past the message bound, or whose messages span more than
the thread window, is written as parts, part 0 at the document's address and part n at
`part_id(document_id, n)`, each citing the part before it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, Final, NamedTuple

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints
from pydantic import ValidationError as PydanticValidationError

from server.core import mail_domains
from server.knowledge.domain.issue_thread import RecordInvalid
from server.knowledge.domain.kinds import mail
from server.knowledge.domain.mail_guard import ExternalSenders
from server.knowledge.domain.source_fields import ITEM_TYPE_KEY

# The media type a put, or a put_batch entry, sends an email thread's record under.
MEDIA_TYPE: Final = "application/vnd.loom.email-thread+json"
# The copies' `ingested_format` and their item type.
FORMAT: Final = "email_thread"
# The word a claim answers among `server_features` once every live process composes such
# a record: a worker sends one only then.
PUT_FEATURE: Final = "email_thread_put"
# schemas/migrations/468_email_thread_shape_gate.sql: a put of a record is taken only once
# every live process runs it, as an older build would store the record's JSON as text.
EMAIL_THREAD_SHAPE_MIGRATION: Final = 468
# The metadata keys of a thread's copies: the mailbox it was read from, the thread's key,
# the part a copy holds, and on part 0 how many parts the thread was written as.
MAILBOX_KEY: Final = "mailbox"
THREAD_KEY: Final = "thread_key"
PART_KEY: Final = "part"
PARTS_KEY: Final = "parts"
# The relation from each later part to the part before it.
CONTINUES: Final = "continues"

_Url = Annotated[str, StringConstraints(max_length=2048, pattern=r"^(https?://\S+)?$")]
_Email = Annotated[str, StringConstraints(max_length=320, pattern=r"^([^@\s]+@[^@\s]+)?$")]
_Id = Annotated[str, StringConstraints(max_length=998)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)


class MailPerson(_Record):
    """A sender or a visible recipient: a display name and an address, either '' when the
    header gives none; the address is stored lower-cased."""

    name: str = Field(default="", max_length=256)
    email: _Email = ""


class Attachment(_Record):
    """An attachment's name and size; its content never leaves the sender."""

    name: str = Field(default="", max_length=256)
    bytes: int = Field(default=0, ge=0)


class EmailThreadMessage(_Record):
    message_id: str = Field(..., min_length=1, max_length=998)
    in_reply_to: _Id = ""
    references: list[_Id] = Field(default_factory=list, max_length=200)
    subject: str = Field("", max_length=998)
    sender: MailPerson = MailPerson()
    to: list[MailPerson] = Field(default_factory=list, max_length=500)
    cc: list[MailPerson] = Field(default_factory=list, max_length=500)
    sent_at: AwareDatetime
    url: _Url = ""
    body_text: str = ""
    # By name; only the headers that mark automated mail are kept, the rest dropped.
    headers: dict[Annotated[str, StringConstraints(max_length=128)], _Id] = Field(
        default_factory=dict, max_length=100
    )
    content_type: str = Field("", max_length=255)
    encrypted: bool = False
    attachments: list[Attachment] = Field(default_factory=list, max_length=200)


class EmailThreadRecord(_Record):
    mailbox: _Email = Field(..., min_length=3)  # the named mailbox the thread was read from
    conversation_id: _Id = ""
    messages: list[EmailThreadMessage] = Field(..., min_length=1, max_length=10_000)


def parse(text: str) -> EmailThreadRecord:
    """The record `text` holds; RecordInvalid naming the first field the format refuses."""
    try:
        return EmailThreadRecord.model_validate_json(text)
    except PydanticValidationError as e:
        first = e.errors(include_input=False, include_url=False)[0]
        raise RecordInvalid(".".join(map(str, first["loc"])) or "record") from None


def mailbox_of(record: EmailThreadRecord) -> str:
    """The mailbox a record names, as a source names its mailboxes: lower-cased."""
    return record.mailbox.strip().lower()


def _address(person: MailPerson) -> mail.EmailAddress:
    return mail.EmailAddress(person.name, person.email.lower())


def messages_of(record: EmailThreadRecord, conversation: str) -> tuple[mail.EmailMessage, ...]:
    """The composer's messages of `record`, every one in `conversation`: each address
    lower-cased, and of its headers only those that mark automated mail, by lower-cased
    name."""
    return tuple(
        mail.EmailMessage(
            message_id=m.message_id,
            conversation_id=conversation,
            in_reply_to=m.in_reply_to,
            references=tuple(m.references),
            subject=m.subject,
            sender=_address(m.sender),
            to=tuple(map(_address, m.to)),
            cc=tuple(map(_address, m.cc)),
            sent_at=m.sent_at.astimezone(UTC),
            url=m.url,
            body_text=m.body_text,
            headers={
                name: value
                for raw, value in m.headers.items()
                if (name := raw.strip().lower()) in mail.AUTOMATED_HEADERS
            },
            content_type=m.content_type.strip().lower(),
            encrypted=m.encrypted,
            attachments=tuple((a.name, a.bytes) for a in m.attachments),
        )
        for m in record.messages
    )


def part_id(document_id: str, n: int) -> str:
    """The id the copy of part `n` of the thread `document_id` is addressed by: the
    document's own for part 0."""
    return document_id if n == 0 else f"{document_id}#part-{n}"


def parts_of(metadata: Mapping[str, Any]) -> int:
    """How many parts the first part of a thread, whose copy's metadata is `metadata`,
    says the thread was written as; 0 for any other copy."""
    parts = metadata.get(PARTS_KEY)
    first = metadata.get(PART_KEY) == 0 and metadata.get(ITEM_TYPE_KEY) == FORMAT
    return parts if first and type(parts) is int and parts > 0 else 0


class Part(NamedTuple):
    """One part of a thread as its copy is written: its record and its composed text."""

    record: mail.EmailThreadRecord
    composed: mail.ComposedThread


class Thread(NamedTuple):
    """A record as its copies are written: the mailbox it names, its parts in order (none
    when every message is automated mail the composer leaves out or a sender rule drops),
    the automated messages left out, and those the sender rules left out: outside senders'
    under `exclude`, and those a sender exclusion names."""

    mailbox: str
    parts: tuple[Part, ...]
    automated_left_out: int
    external_left_out: int = 0
    excluded_left_out: int = 0

    def updated_at(self) -> datetime | None:
        """When the thread's last message was sent; None for a thread with no part."""
        return self.parts[-1].composed.item_time if self.parts else None


@dataclass(frozen=True, slots=True)
class SenderRules:
    """What a mail source keeps of each message, by its sender: `inside`, the org's
    verified domains, any other sender being outside; `external`, the rule in force for
    an outside sender (`mail_guard.external_senders_effective`); `exclusions`, addresses
    and `@domain`s whose messages are left out; whether automated mail is kept; and
    whether a message's turn lists its attachments' names and sizes. The domains and
    exclusions are in their normal form (`mail_domains.normalized`,
    `mail_guard.sender_exclusions_of`). No field has a default, so every caller states
    each rule (`mail_access.sender_rules`) and none keeps every body by omission."""

    inside: frozenset[str]
    external: ExternalSenders
    exclusions: frozenset[str]
    automated: mail.AutomatedSenders
    attachment_names: bool


def _sender(address: str) -> tuple[str, str]:
    """A sender's address and its domain in the form exclusions and verified domains are
    kept in: the local part at the domain's normal form (`mail_domains.of_email`), so a
    U-label and its A-label match; '' for each when the address has no such domain."""
    domain = mail_domains.of_email(address)
    return (f"{address.rpartition('@')[0]}@{domain}", domain) if domain else ("", "")


class Kept(NamedTuple):
    """A thread's messages as a source's sender rules keep them (`apply_senders`): those
    written, those left out, and how many were left out for an outside sender and for an
    exclusion."""

    messages: list[mail.EmailMessage]
    left_out: list[mail.EmailMessage]
    external: int
    excluded: int


def apply_senders(messages: Sequence[mail.EmailMessage], rules: SenderRules) -> Kept:
    """`messages` as `rules` keep them, before they are threaded: those a sender exclusion
    names left out, an outside sender's left out under `exclude` or kept with no body
    under `omit_bodies`, and the attachment list dropped when the source lists no
    attachment names. A message left out stays readable to the quote strip (`compose`),
    so a reply keeps none of its text."""
    kept: list[mail.EmailMessage] = []
    left_out: list[mail.EmailMessage] = []
    external = 0
    for m in messages:
        address, domain = _sender(m.sender.address)
        if address in rules.exclusions or f"@{domain}" in rules.exclusions:
            left_out.append(m)
            continue
        if not domain or domain not in rules.inside:
            if rules.external == "exclude":
                external += 1
                left_out.append(m)
                continue
            if rules.external == "omit_bodies":
                m = dataclasses.replace(m, body_omitted=True)
        if not rules.attachment_names and m.attachments:
            m = dataclasses.replace(m, attachments=())
        kept.append(m)
    return Kept(kept, left_out, external, len(left_out) - external)


def _quoting(
    record: mail.EmailThreadRecord, left_out: Sequence[mail.EmailMessage]
) -> mail.EmailThreadRecord:
    """`record` with the messages the sender rules left out among those its composer reads
    only to strip the copies its messages quote (`EmailThreadRecord.context`): a reply
    to a left-out message, or one sent after it, is read against it."""
    if not left_out:
        return record
    context = sorted((*record.context, *left_out), key=mail.sent_order)
    return dataclasses.replace(record, context=tuple(context))


def compose(
    record: EmailThreadRecord,
    document_id: str,
    *,
    window_days: int,
    per_thread_max: int,
    senders: SenderRules,
) -> Thread:
    """`record`, the thread `document_id`, as its parts: one conversation, the record's
    or else the document's, its messages kept as `senders` says (`apply_senders`), cut at
    `per_thread_max` messages and at `window_days` from a part's first, automated mail
    left out and counted unless the source includes it, each part composed by the mail
    composer, which strips the copies its messages quote of a message left out too."""
    conversation = record.conversation_id or document_id
    kept = apply_senders(messages_of(record, conversation), senders)
    threads = mail.thread_records(
        kept.messages,
        window_days=window_days,
        per_thread_max=per_thread_max,
        automated_senders=senders.automated,
    )
    return Thread(
        mailbox=mailbox_of(record),
        parts=tuple(
            Part(r, mail.compose_thread(_quoting(r, kept.left_out))) for r in threads.records
        ),
        automated_left_out=threads.automated_left_out,
        external_left_out=kept.external,
        excluded_left_out=kept.excluded,
    )


__all__ = [
    "CONTINUES",
    "EMAIL_THREAD_SHAPE_MIGRATION",
    "FORMAT",
    "MAILBOX_KEY",
    "MEDIA_TYPE",
    "PARTS_KEY",
    "PART_KEY",
    "PUT_FEATURE",
    "THREAD_KEY",
    "Attachment",
    "EmailThreadMessage",
    "EmailThreadRecord",
    "Kept",
    "MailPerson",
    "Part",
    "RecordInvalid",
    "SenderRules",
    "Thread",
    "apply_senders",
    "compose",
    "mailbox_of",
    "messages_of",
    "parse",
    "part_id",
    "parts_of",
]
