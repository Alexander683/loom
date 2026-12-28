"""Separate a conditional question about one Python class from a two-class report."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import _COMMAND, sentences, simple_report
from loom.file_scoped_pairs import directories_agree, indexed_class
from loom.file_selection import (
    _EXCLUSION,
    _OTHER_INTENT,
    _OTHER_OWNER,
    _locations,
    _ordered_anchors,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tree_sitter import Node

    from loom.file_catalog import FileCatalog, _Declaration
    from loom.file_scoped_pairs import Method

_SCOPE = re.compile(
    r"\b(?:file|files|path|paths|modules?|packages?|directories|directory|sources?|"
    r"implementations?|definitions?|locations?|branches?|repositories|repository|"
    r"caller|callee|instead|alternate|other|another|different|separate|both|"
    r"should|must|required|needed|also|including|included|show[n]?|under|"
    r"within|outside|inside|checkout|revision|tagged|commit|version|fork|main)\b",
    re.I,
)
_QUESTION = re.compile(
    r"(How|Where|What) does ([A-Z]\w*) ([a-z]+)(?: (?:the |an? )?([a-zA-Z-]+(?: [a-zA-Z]+)?))? "
    r"(when|if|whose) ([a-zA-Z]+(?: [a-zA-Z]+){1,10})",
    re.ASCII,
)


def _primary(body: Node) -> Node | None:
    for step in body.named_children:
        if step.is_extra:
            continue
        if (
            step.type == "expression_statement"
            and step.named_child_count == 1
            and (first := step.named_child(0))
            and first.type == "string"
        ):
            continue
        return step
    return None


def returned(body: Node, words: Callable[[str], frozenset[bytes]]) -> tuple[frozenset[bytes], bool]:
    """Distinguish a returned field from a condition that merely mentions it."""
    empty = frozenset[bytes](), False
    step = _primary(body)
    if not step:
        return empty
    if step.type == "if_statement":
        test = step.child_by_field_name("condition")
        block = step.child_by_field_name("consequence")
        if not test or not block or test.end_byte - test.start_byte > 128:
            return empty
        checked = re.fullmatch(rb"self\.(\w+) is not None", test.text or b"")
        if (
            checked
            and (result := _primary(block))
            and result.type == "return_statement"
            and result.text == b"return self." + checked[1]
        ):
            return words(checked[1].decode()), False
    if step.type == "return_statement" and step.end_byte - step.start_byte <= 512:
        # A condition on a different collection cannot establish the size
        # of the one being inspected. Ignore strings and nested scopes.
        item: Node | None = step.named_child(0)
        while item and item.type in ("parenthesized_expression", "boolean_operator"):
            if item.type == "boolean_operator":
                if not any(c.type == "and" for c in item.children):
                    return empty
                item = item.child_by_field_name("left")
            else:
                item = item.named_child(0)
        if (
            item
            and item.type == "call"
            and (typed := re.fullmatch(rb"isinstance\((\w+), dict\)", item.text or b""))
        ):
            parent = item.parent
            right = (
                parent.child_by_field_name("right")
                if parent and parent.type == "boolean_operator"
                else None
            )
            if (
                right
                and right.type == "comparison_operator"
                and right.text == b"len(" + typed[1] + b") == 1"
            ):
                return frozenset(), True
    return empty


class Subject(NamedTuple):
    owner: _Declaration
    report: str
    operand: str
    relation: str
    clause: str

    def supports(
        self, methods: tuple[Method, ...], terms: Callable[[str], Iterator[bytes]]
    ) -> bool:
        """Check the request against direct methods in the requested class only."""
        members = [
            m
            for m in methods
            if m.declaration.qualified.rpartition("::")[0] == self.owner.qualified
        ]
        context = frozenset(terms(self.clause))
        if not self.operand:
            # A question about a repeated request can name a value in the
            # report and condition, with no direct object after "return".
            shared = context.intersection(terms(self.report))
            return any(shared & method.operation & method.returned[0] for method in members)
        noun = self.operand.split()[-1]
        expected = frozenset(terms("dict" if noun == "dictionary" else noun))
        if not expected:
            return False
        if self.relation == "whose":
            # A container check and the code handling a key may live in
            # different methods. Require the property in both places.
            details = frozenset(terms(self.clause.split()[-1]))
            prop = frozenset(terms(self.clause.split("only ")[1].split(" ")[0]))
            return bool(
                details
                and prop
                and any(m.returned[1] and expected | details <= m.body for m in members)
                and any(prop | details <= m.body for m in members)
            )
        # The operation and the condition cannot come from different methods.
        tail = frozenset(terms(" ".join(self.clause.split()[-2:])))
        return len(tail) == 2 and any(
            expected <= m.operation and tail <= m.body and any(tail & c for c in m.conditions)
            for m in members
        )


def _report(lead: str, anchors: tuple[str, ...]) -> bool:
    # A class can itself be the subject. A test run can be the event
    # even when the question asks about the implementation.
    text = lead
    for name in anchors:
        text = re.sub(rf"\b{re.escape(name)}\b", "Identifier", text)
    if text.startswith("Identifier "):
        text = "The " + text
    text = re.sub(r"^((?:The|Our|My) Identifier) test ", r"\1 ", text)
    text = re.sub(r"( during (?:a|the) [a-z]+) check\b", r"\1", text)
    return (
        not _OTHER_INTENT.search(text)
        and not re.search(
            r"\b(?:to|from|for|on|at|with|by|then|before|after|in(?! the [a-z]+ contents of))\b",
            text,
            re.I,
        )
        and simple_report(text)
        and bool(
            re.match(
                r"(?:(?:Our|The|My|An?) Identifier (?:[a-z]+s|was|is) "
                r"|(?:I|We) (?:noticed|saw|observed) )",
                text,
            )
        )
    )


def request(catalog: FileCatalog, query: str) -> Subject | None:
    parts = sentences(query)
    if len(parts) != 2 or parts[0].asked or not parts[1].asked:
        return None
    lead, question = parts[0].text, parts[1].text
    if not (hit := _QUESTION.fullmatch(question)):
        return None
    what, name, verb, obj, relation, clause = hit.groups()
    if (
        _EXCLUSION.search(query)
        or _OTHER_OWNER.search(query)
        or _OTHER_INTENT.search(question)
        or _SCOPE.search(query)
        or _COMMAND.search(query)
        or re.search(
            r"\b(?:and|or|if|to|when|that|then|also|not|never|except|no)\b",
            verb + " " + (obj or ""),
            re.I,
        )
        or (verb != "return" and re.search(r"\b(?:for|to|from|that|by)\b", clause, re.I))
        or re.search(
            r"\b(?:and|or|in|then|where|why|how|who|what|which|without|never|not|before|after|while|during)\b",
            clause,
            re.I,
        )
    ):
        return None
    if what == "What":
        if verb != "return" or obj or relation == "whose" or not clause.endswith(" again"):
            return None
    elif not obj or verb == "return":
        return None
    if relation == "whose" and not (
        obj in ("one-item dictionary", "one-item dict")
        and re.fullmatch(
            r"(?:its )?only key (?:matches|equals|is) (?:an? |the )?(?:[a-z]+ )?[a-z]+", clause
        )
    ):
        return None
    anchors = _ordered_anchors(query)
    # Only refine a two-file name match. Do not create a new suggestion
    # when another rule already required an independent live preview.
    if len(anchors) != 2 or _ordered_anchors(question) != (name,) or not _report(lead, anchors):
        return None
    owner = indexed_class(catalog, name)
    other = indexed_class(catalog, next(n for n in anchors if n != name))
    if (
        not owner
        or not other
        or other.name not in parts[0].words
        or owner.path == other.path
        or not _locations(query, (owner.path, other.path))
        or not directories_agree(catalog, query, owner.path, other.path)
    ):
        return None
    return Subject(owner, lead, obj or "", relation, clause)
