"""Locate two operations explicitly scoped to named Python classes."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import sentences
from loom.file_selection import _EXCLUSION, _OTHER_INTENT, _OTHER_OWNER, _locations

if TYPE_CHECKING:
    from tree_sitter import Node

    from loom.file_catalog import FileCatalog

_Terms = Callable[[str], Iterator[bytes]]
_Words = frozenset[bytes]
_OPEN = re.compile(r"^(?i:(?:find|show|locate|identify|point) (?:me )?(?:to )?(?:both )?)")
_STEP = re.compile(
    r"(?i:(?:the|which|what) (?:part|code|method|branch) (?:of|in|inside|within) )"
    r"([A-Z][a-zA-Z]+) (?:that |which )?([a-z]+s) ([a-z]+(?:[ -][a-z]+)*)"
    r"(?: like [0-9][0-9.]*[0-9])?"
)
_OTHER = re.compile(
    r"\b(?:not|no|never|cannot|without|instead|except|excluding|unless|neither|nor|or|only|"
    r"also|else|another|caller|callee|reference|definition|trace|follow|plus|alongside|"
    r"where|who|why|which|what|how|then|rather|but|whose|that|it|they|as|if|"
    r"while|when|after|by|against|via|to|since|because|once|including)\b"
)


class _Location(NamedTuple):
    name: str
    path: str
    verb: bytes
    words: _Words


def _step(catalog: FileCatalog, step: str, terms: _Terms) -> _Location | None:
    part = _STEP.fullmatch(step)
    if not part or _OTHER.search(part[3]):
        return None
    name, verb, rest = part.groups()
    owners = catalog._owners.get(name, ())
    if len(owners) != 1 or owners[0].kind != "class":
        return None
    # An ordering modifier may refer back to an operand of this action.
    # It cannot introduce a different object or provide a missing term.
    body, _, order = rest.partition(" before ")
    operation = next(terms(verb), b"")
    words = frozenset(terms(body)).difference(terms(name), (operation,))
    if order and not words.intersection(terms(order.split()[-1])):
        return None
    if not operation or len(words) < 2:
        return None
    return _Location(name, owners[0].path, operation, words)


def request(catalog: FileCatalog, query: str, terms: _Terms) -> tuple[_Location, _Location] | None:
    if (
        " and " not in query
        or _OTHER_INTENT.search(query)
        or _OTHER_OWNER.search(query)
        or _EXCLUSION.search(query)
    ):
        return None
    parts = sentences(query)
    if len(parts) != 1:
        return None
    steps = re.split(r",? and ", _OPEN.sub("", parts[0].action, count=1))
    if len(steps) != 2:
        return None
    left, right = (_step(catalog, step, terms) for step in steps)
    if not left or not right or left.name == right.name:
        return None
    if not left.words - right.words or not right.words - left.words:
        return None
    if not _locations(query, tuple(dict.fromkeys((left.path, right.path)))):
        return None
    return left, right


class Method(NamedTuple):
    owner: str
    verbs: _Words
    identifiers: _Words
    splits: tuple[_Words, ...]
    rejections: tuple[_Words, ...]


def owner(catalog: FileCatalog, fn: Node, label: str, path: str) -> str:
    """Check both direct declarations, including their spans in this checkout."""
    block = fn.parent
    cls = block.parent if block and block.type == "block" else None
    if not cls or cls.type != "class_definition" or cls.has_error:
        return ""
    if not cls.parent or cls.parent.type != "module" or cls.parent.has_error:
        return ""
    name = cls.child_by_field_name("name")
    if not name or not name.text:
        return ""
    subject = name.text.decode()
    rows = catalog._owners.get(subject, ())
    if len(rows) != 1:
        return ""
    row = rows[0]
    if (
        row.kind != "class"
        or row.path != path
        or row.start != cls.start_point.row + 1
        or row.end != cls.end_point.row + 1
        or row.qualified != path[:-3].replace("/", ".") + "::" + subject
    ):
        return ""
    methods = catalog._owners.get(label, ())
    if len(methods) > 128:
        return ""
    targets = [d for d in methods if d.qualified == row.qualified + "::" + label]
    if (
        len(targets) != 1
        or targets[0].path != path
        or targets[0].kind not in ("method", "function")
    ):
        return ""
    if targets[0].start != fn.start_point.row + 1 or targets[0].end != fn.end_point.row + 1:
        return ""
    return subject


def _slice(value: Node) -> tuple[bytes, bytes] | None:
    """Look through a call on the result, as in text[2:].strip()."""
    if value.type == "call":
        fn = value.child_by_field_name("function")
        receiver = fn.child_by_field_name("object") if fn and fn.type == "attribute" else None
        if not receiver:
            return None
        value = receiver
    if value.type != "subscript" or value.named_child_count != 2:
        return None
    name = value.child_by_field_name("value")
    span = value.child_by_field_name("subscript")
    if not name or name.type != "identifier" or not span or span.type != "slice":
        return None
    return name.text or b"", (span.text or b"").replace(b" ", b"")


def _separates(node: Node) -> bool:
    left, right = node.child_by_field_name("left"), node.child_by_field_name("right")
    if not left or left.type != "pattern_list" or not right or right.type != "expression_list":
        return False
    if left.named_child_count != 2 or right.named_child_count != 2:
        return False
    a, b = map(_slice, right.named_children)
    if not a or not b or a[0] != b[0] or not re.fullmatch(rb":(?:\d+|[a-zA-Z_]\w*)", a[1]):
        return False
    return b[1] == a[1][1:] + b":"


def rejection(node: Node, words: Callable[[str], _Words]) -> _Words:
    """Keep the operands of the condition that leads to this raise."""
    block = node.parent
    guard = block.parent if block else None
    if not guard or guard.type not in ("if_statement", "elif_clause") or not node.named_child_count:
        return frozenset()
    if (
        not block
        or block.named_child_count != 1
        or not (test := guard.child_by_field_name("condition"))
    ):
        return frozenset()
    found: set[bytes] = set()
    pending = [test]
    while pending:
        part = pending.pop()
        if part.type == "identifier":
            found.update(words((part.text or b"").decode()))
        elif part.type == "string":
            if (
                part.text in (b'""', b"''")
                and part.parent
                and part.parent.type == "comparison_operator"
            ):
                found.update(words("empty"))
        elif part.type in ("lambda", "true", "false"):
            return frozenset()
        elif part.type != "comment":
            pending.extend(part.named_children)
    return frozenset(found)


def split(node: Node, words: Callable[[str], _Words]) -> _Words:
    if not _separates(node) or not (left := node.child_by_field_name("left")):
        return frozenset()
    return frozenset(
        w
        for term in left.named_children
        if term.type == "identifier"
        for w in words((term.text or b"").decode())
    )


def call(node: Node) -> str:
    target = node.child_by_field_name("function")
    if target and target.type == "attribute":
        target = target.child_by_field_name("attribute")
    if target and target.type == "identifier" and target.text:
        return target.text.decode().lstrip("_").partition("_")[0]
    return ""


def _supports(action: _Location, other: _Location, method: Method, terms: _Terms) -> bool:
    if method.owner != action.name:
        return False
    words = method.identifiers & action.words
    if action.verb in terms("separate split unpack"):
        return any(
            len(pair & action.words) >= 2 and pair & (action.words - other.words)
            for pair in method.splits
        )
    if action.verb in terms("reject raise"):
        return any(
            guard & action.words
            and len(hits := (guard & action.words) | words) >= 2
            and hits - other.words
            for guard in method.rejections
        )
    return action.verb in method.verbs and len(words) >= 2 and bool(words - other.words)


def paths(
    catalog: FileCatalog, query: str, evidence: tuple[Method, ...], terms: _Terms
) -> tuple[str, ...]:
    pair = request(catalog, query, terms)
    if not pair:
        return ()
    for action, other in (pair, pair[::-1]):
        if not any(_supports(action, other, method, terms) for method in evidence):
            return ()
    return tuple(dict.fromkeys(loc.path for loc in pair))
