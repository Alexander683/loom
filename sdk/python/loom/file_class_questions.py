"""Find the requested Python class when another class describes the observation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import class_subject, sentences, simple_report
from loom.file_scoped_pairs import (
    OTHER_CLASS_TARGET,
    directories_agree,
    indexed_class,
    leading,
    restricted_location,
)
from loom.file_selection import (
    _EXCLUSION,
    _OTHER_INTENT,
    _OTHER_OWNER,
    _locations,
    _ordered_anchors,
    class_report,
    class_request,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from tree_sitter import Node

    from loom.file_catalog import FileCatalog, _Declaration
    from loom.file_scoped_pairs import Method


_SCOPE = re.compile(
    r"\b(?:paths?|files?|modules?|branches|branch|checkout|fork|directories|directory|"
    r"repos?|repository|repositories|commit|tag|version|revision|packages?|implementation|"
    r"definitions?|declarations?|locations?|sources?|callers?|callees?|helpers?|classes|"
    r"target|need(?:s|ed)?|want(?:s|ed)?|requested|required|include|included|shown|mandatory|"
    r"both|another|other|different|second|also|too|together|separate|instead|"
    r"outside|inside|under|within|via|against|from|before|at least|should|must|will)\b",
    re.I,
)
_EXTRA = re.compile(
    r"\b(?:and|if|whose|after|while|during|since|first|besides|"
    r"only|additional|by|using|show|explain|find|point)\b",
    re.I,
)


def reinserts(node: Node) -> bool:
    """Check that the method puts a popped value back at the same mapping key."""
    if node.end_byte - node.start_byte > 512:
        return False
    return bool(
        re.fullmatch(
            rb"([a-zA-Z_]\w*(?:\.[a-zA-Z_]\w*)*)\[\s*([a-zA-Z_]\w*)\s*\]\s*=\s*"
            rb"\1\.pop\(\s*\2\s*\)",
            node.text or b"",
        )
    )


def call_objects(node: Node, words: Callable[[str], frozenset[bytes]]) -> frozenset[bytes]:
    """Keep the named operation, receiver and direct arguments of this call together."""
    parts: set[bytes] = set()
    pending = [node]
    while pending:
        current = pending.pop()
        if current.type == "identifier":
            parts.update(words((current.text or b"").decode()))
        elif current is node or current.type in {
            "argument_list",
            "attribute",
            "keyword_argument",
            "subscript",
        }:
            pending.extend(current.named_children)
    return frozenset(parts)


def guarded_action(
    node: Node, words: Callable[[str], frozenset[bytes]]
) -> tuple[frozenset[bytes], frozenset[bytes]] | None:
    """A decision can select a call or a literal option on the first line of its branch."""
    block = node.child_by_field_name("consequence")
    if (
        not block
        or not block.named_child_count
        or not (step := block.named_child(0))
        or step.type not in {"return_statement", "expression_statement"}
    ):
        return None
    if step.named_child_count != 1:
        return None
    call = step.named_child(0)
    if not call or call.type != "call" or not (fn := call.child_by_field_name("function")):
        return None
    if fn.type == "attribute":
        fn = fn.child_by_field_name("attribute")
    if not fn or fn.type != "identifier":
        return None
    name = (fn.text or b"").decode()
    if name != "setdefault":
        return words(leading(name)), call_objects(call, words)
    args = call.child_by_field_name("arguments")
    if (
        args
        and args.named_child_count == 2
        and (field := args.named_child(0))
        and field.type == "string"
        and field.end_byte - field.start_byte <= 66
    ):
        match = re.fullmatch(rb"""['"]([a-z_]+)['"]""", field.text or b"")
        if match:
            return words(leading(match[1].decode())), call_objects(call, words)
    return None


class Question(NamedTuple):
    owner: _Declaration
    action: str
    report: str

    def supports(
        self, methods: tuple[Method, ...], terms: Callable[[str], Iterator[bytes]]
    ) -> bool:
        """Match the action, or the observation a pronoun refers to, inside the requested class."""
        members = [
            m
            for m in methods
            if m.declaration.qualified.rpartition("::")[0] == self.owner.qualified
        ]
        first, _, rest = self.action.partition(" ")
        verb = next(terms(first), b"")
        if first in {"decide", "decides", "choose", "chooses"}:
            decision = re.fullmatch(
                r"to ([a-z]+) (?:the |an? )?(?:final )?((?:[A-Za-z]+ )?[A-Za-z]+) in ([a-z]+) "
                r"(?:mode|state)(?: when (?:I|we) leave [a-z]+ at (?:the|its) default)?",
                rest,
            )
            if not decision or not all(tuple(terms(w)) for w in decision[2].split()):
                return False
            choice, subject, mode = (set(terms(part)) for part in decision.groups())
            return any(
                subject <= objects.union(terms(self.owner.name))
                and mode.intersection(guard)
                and choice.intersection(operation)
                for method in members
                for guard, operation, objects in method.choices
            )
        movement = first in {"move", "moves"} and re.fullmatch(
            r"(?:(?:older|newer|shorter|longer|smaller|larger|earlier|later|higher|lower) )?"
            r"(?:([A-Za-z]+) )?([a-z]+) behind (?:the )?(?:more )?[a-z]+ one",
            rest,
        )
        if movement and (modifier := movement[1]):
            # A qualifier may name the class's domain. Still require the
            # object itself in the method performing the reinsertion.
            scope = set(terms(modifier))
            if not scope or not any(scope <= m.identifiers for m in members):
                return False
        obj = re.fullmatch(r"(?:(?:the|an?|its|this|that|those|these) )?([a-z]+(?: [a-z]+)?)", rest)
        if not movement and (not obj or not all(tuple(terms(w)) for w in obj[1].split())):
            return False
        observed = set(terms(self.report))
        refers = re.fullmatch(r"(?:this|that|these|those) ([a-z]+)", rest)
        for method in members:
            identifiers = method.identifiers
            if obj and verb in method.verbs and set(terms(obj[1])) <= identifiers:
                noun = set(terms(obj[1].split()[-1]))
                name = method.declaration.qualified.rpartition("::")[2]
                if (
                    verb in terms(leading(name))
                    and noun <= method.operation
                    or any(
                        verb in action and noun <= objects for action, objects in method.invocations
                    )
                ):
                    return True
            # A mapping can move an entry by popping and reinserting its key.
            if (
                movement
                and set(terms(movement[2])) & identifiers
                and (
                    not movement[1]
                    or movement[1].isupper()
                    or set(terms(movement[1])) <= identifiers
                )
                and verb in identifiers
                and method.reinserts
            ):
                return True
            if refers and len(observed & identifiers) >= 2:
                if (
                    first in {"make", "makes", "draw", "draws"}
                    and refers[1] in {"choice", "distinction", "decision"}
                    and any(c & observed for c in method.conditions)
                ):
                    return True
        return False


def _observation(report: str, name: str) -> bool:
    # A test can supply the input. A request to locate the test needs another file.
    if re.search(
        r"\b(?:questions?|answers?|requests?|requested|requesting|part of|code|too|add|"
        r"included|targets?|expected|cover|wish|seeking|interested|appears?)\b",
        report,
        re.I,
    ):
        return False
    if class_report(report):
        return not restricted_location(report)
    text = re.sub(rf"\b{re.escape(name)}\b", "Component", report)
    if re.match(r"^In (?:an?|the|my|our) Component test, (?=[a-z]+ing )", text):
        text = "The " + text.split(", ", 1)[1]
        text = re.sub(r",? but (?=[a-z]+ing )", " but the ", text)
    elif re.search(r" in (?:my|our|the|an?) Component test$", text):
        text = text.rsplit(" in ", 1)[0].replace(", but ", " but ")
    elif (
        not re.match(
            r"^(?:I|We) (?:registered|created|configured|installed|used|added|selected|loaded) "
            r"(?:an?|the|my|our) (?:[a-z]+ )?Component(?: |$)",
            text,
        )
        or class_request(text.partition("Component")[2])
        or re.search(r"\b(?:and|but|at|on|in|request|code)\b", text, re.I)
    ):
        return False
    else:
        # A recognized first-person setup has already been checked after the class.
        return _simple_observation(text)
    # An ordinal inside the test input is a data position.
    statement = re.sub(
        r"(?<=ing the )(?:first|last) (?=(?:[a-z]+ )?(?:entry|row|item|element|record)\b)",
        "",
        text,
    )
    return not class_request(statement) and _simple_observation(text)


def _simple_observation(text: str) -> bool:
    return bool(
        not _OTHER_INTENT.search(text)
        and not restricted_location(text)
        and not re.search(
            r"\b(?:not|nor|never|neither|cannot|or|either|then|plus|alongside|"
            r"asked|please|requires?|expect|expecting)\b|n't\b",
            text,
            re.I,
        )
        and simple_report(text)
        and re.match(r"(?:(?:The|My|Our|An?) [a-zA-Z]+ |(?:I|We) [a-z]+ed )", text)
    )


def request(catalog: FileCatalog, query: str) -> Question | None:
    if "  " in query:
        return None
    parts = sentences(query)
    if len(parts) != 2 or parts[0].asked == parts[1].asked:
        return None
    question, lead = parts if parts[0].asked else parts[::-1]
    role = class_subject(question.action)
    if (
        not role
        or not re.fullmatch("[a-z][a-zA-Z -]+", role.action)
        or _OTHER_OWNER.search(query)
        or _OTHER_INTENT.search(question.text)
        or _EXCLUSION.search(query)
        or _SCOPE.search(query)
        or OTHER_CLASS_TARGET.search(role.action)
        or _EXTRA.search(role.action)
        or re.search(
            r"\b(?:on|for|in(?! [a-z]+ (?:mode|state)\b)|at(?! (?:its|the) default$))\b",
            role.action,
            re.I,
        )
        or _ordered_anchors(role.action)
    ):
        return None
    # The live preview checks explicit action names in a simple report.
    # Conditional requests with a leading report use the branch validator.
    if not parts[0].asked and (class_report(lead.text) or question.has("when")):
        return None
    names = [word for word in re.findall(r"\b[A-Z]\w*\b", query) if word in catalog._owners]
    if len(names) != 2 or len(set(names)) != 2 or role.name not in names:
        return None
    names.remove(role.name)
    context = names[0]
    anchors = _ordered_anchors(query)
    if (
        context not in lead.words
        or not anchors
        or set(anchors) - {context, role.name}
        or not _observation(lead.text, context)
    ):
        return None
    owner = indexed_class(catalog, role.name)
    other = indexed_class(catalog, context)
    if (
        not owner
        or not other
        or owner.path == other.path
        or not _locations(query, (owner.path,))
        or not directories_agree(catalog, query, owner.path, other.path)
    ):
        return None
    return Question(owner, role.action, lead.text.replace(context, ""))
