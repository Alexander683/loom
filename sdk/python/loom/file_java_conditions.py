"""Locate a guarded selector fallback or a depth limit on a Java parent walk."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from loom.file_construction import _Unit
from loom.file_endpoints import _BUDGET, _matches_span, _parser, _statements, _text, _type
from loom.file_fallbacks import _body, _name
from loom.file_intent import sentences, simple_report
from loom.file_selection import _OTHER_INTENT, _ordered_anchors, _root, _spelling

if TYPE_CHECKING:
    from tree_sitter import Node

    from loom.file_catalog import FileCatalog


_MISSING = re.compile(
    r"(?:(?:an?|the|my|our) (?:[a-z]+ in (?:an?|the) (?:[a-z]+ )?)?([a-z]+) has )?"
    r"no ([a-z]+) (?:is )?(?:marked|flagged|tagged) (?:as )?([a-z]+)"
    r"(?:,? (?:but|yet) (?:the|my|our) [a-z]+ (?:still )?"
    r"(?:includes|contains|returns|emits|produces) an? ([a-z]+))?"
)
_CHOICE = r"(?:the )?(?:fallback|default) ([a-z]+)"
_PICK = re.compile(
    rf"(?:where is {_CHOICE} (?:picked|chosen|selected)"
    rf"|which (?:method|file|branch) (?:picks|chooses|selects) {_CHOICE})"
)
_DEPTH = re.compile(
    r"(?:where is (?:the )?(?:depth )?(?:limit|cap) on|which (?:method|file|check) "
    r"(?:limits|caps)) how (?:far|high) up (?:the ([a-z]+) )?(?:the )?"
    r"([a-z]+) (?:check|lookup|search) (?:looks|goes|searches|climbs|walks)"
)
_NESTED = re.compile(r"\b(?:nest(?:s|ed|ing)?|deep(?:er|ly)?|levels?)\b")
_CONFLICT = re.compile(
    r"\b(?:no|not|never|without|neither|except|before|instead|and|or|then|also|only)\b"
)


class Request(NamedTuple):
    key: str
    context: str
    report: str = ""


def needs_condition(catalog: FileCatalog, query: str) -> bool:
    """A filename in the report cannot verify the guard in the question."""
    if len(query) > 256:
        return False
    text = query.lower()
    return (
        ("how far up " in text or "how high up " in text)
        and ("limit" in text or "cap" in text)
        or "no " in text
        and ("fallback " in text or "default " in text)
        and any(word in text for word in ("marked ", "flagged ", "tagged "))
    ) and all(m.path.endswith(".java") for m in catalog._modules)


def request(query: str, *, cold: bool = False) -> Request | None:
    parts = sentences(query)
    if (
        len(parts) not in (1, 2)
        or _OTHER_INTENT.search(query)
        or _ordered_anchors(query)
        or (len(parts) == 2 and parts[0].asked)
        or (cold and _parser() is None)
    ):
        return None
    report = parts[0].lower if len(parts) == 2 else ""
    action = parts[-1].action.lower()
    if pick := _PICK.fullmatch(action):
        missing = _MISSING.fullmatch(report)
        if not missing or _CONFLICT.search(report.replace("no ", "", 1)):
            return None
        owner, tag, attribute, output = missing.groups()
        if tag == (pick[1] or pick[2]):
            return Request(f"{tag}[{attribute}]", " ".join(filter(None, (owner, output))))
    if depth := _DEPTH.fullmatch(action):
        if report and (
            not _NESTED.search(report)
            or _CONFLICT.search(report)
            or not simple_report("the " + report)
        ):
            return None
        scope = depth[1]
        return Request(
            _root(depth[2]), "" if scope in (None, "tree", "hierarchy") else scope, report
        )
    return None


def _guard(node: Node, condition: str) -> list[Node]:
    if (
        node.type != "if_statement"
        or node.child_by_field_name("alternative")
        or _text(node.child_by_field_name("condition")) != f"({condition})"
        or not (arm := node.child_by_field_name("consequence"))
    ):
        return []
    return _statements(arm) if arm.type == "block" else [arm]


def _parent(method: Node) -> str:
    steps = _body(method)
    if (
        _text(method.child_by_field_name("type")) != "boolean"
        or len(steps) < 2
        or _text(steps.pop()) != "return false;"
    ):
        return ""
    if len(steps) == 1 and steps[0].type == "if_statement":
        branch = steps[0]
        if branch.child_by_field_name("alternative") or not re.fullmatch(
            r"\(\w+ instanceof \w+\)", _text(branch.child_by_field_name("condition"))
        ):
            return ""
        steps = _statements(branch.child_by_field_name("consequence"))
    if (
        len(steps) < 2
        or steps[-1].type not in ("while_statement", "do_statement")
        or not (counter := re.fullmatch(r"int (\w+) = 0;", _text(steps[-2])))
        or len(body := _body(steps[-1])) != 3
        or not (step := re.fullmatch(r"(\w+) = \1\.(?:parent|getParent)\(\);", _text(body[1])))
    ):
        return ""
    cursor, index = step[1], counter[1]
    condition = _text(steps[-1].child_by_field_name("condition"))
    check = _text(body[0].child_by_field_name("condition"))
    if (
        not re.fullmatch(rf"\({index} < [1-9]\d{{0,8}} && {cursor} != null\)", condition)
        or _text(body[2]) not in (index + "++;", "++" + index + ";")
        or not re.fullmatch(rf"\({cursor}(?:\.\w+)*\.{re.escape(_name(method))}\(\)\)", check)
        or len(arm := _guard(body[0], check[1:-1])) != 1
        or _text(arm[0]) != "return true;"
    ):
        return ""
    words = _spelling(_name(method))
    return words[-1] if words else ""


_SELECT = re.compile(
    r'(?:final )?\w+ (\w+) = (\w+)\.(select|query|find)(?:All)?\("([a-z]+)\[([a-z]+)\]"\);'
)


def _fallback(steps: list[Node]) -> str:
    query, flag, loop, guard = steps
    if (
        not (match := _SELECT.fullmatch(_text(query)))
        or not (mark := re.fullmatch(r"boolean (\w+) = false;", _text(flag)))
        or loop.type != "enhanced_for_statement"
        or _text(loop.child_by_field_name("value")) != match[1]
        or len(body := _body(loop)) != 2
        or _text(body[1]) != f"{mark[1]} = true;"
        or len(other := _guard(guard, "!" + mark[1])) != 2
    ):
        return ""
    _, receiver, operation, tag, attribute = match.groups()
    item = _name(loop)
    # Both arms must add the same property to the same collection.
    if (
        not re.fullmatch(
            rf'\w+ {re.escape(item)} = {receiver}\.{operation}First\("{tag}"\);', _text(other[0])
        )
        or len(found := _guard(other[1], f"{item} != null")) != 1
        or _text(found[0]) != _text(body[0])
        or not re.fullmatch(
            rf"\w+\.(?:add|append)\((?:[\w.]+\((?:\w+, )?)?{re.escape(item)}\.\w+\(\)\)\)?;",
            _text(body[0]),
        )
    ):
        return ""
    return f"{tag}[{attribute}]"


def _keys(method: Node) -> Iterator[str]:
    if key := _parent(method):
        yield key
    block = method.child_by_field_name("body")
    pending = [block] if block else []
    while pending:
        node = pending.pop()
        if node.type == "block":
            steps = _statements(node)
            for i in range(len(steps) - 3):
                if steps[i].type == "local_variable_declaration" and (
                    key := _fallback(steps[i : i + 4])
                ):
                    yield key
            pending.extend(steps)
        elif node.type in ("if_statement", "enhanced_for_statement", "for_statement"):
            if _text(node.child_by_field_name("condition")) not in ("(false)", "(true)"):
                pending.extend(_statements(node))


def sites(
    catalog: FileCatalog, sources: Mapping[str, str], digest: Callable[[str], bytes]
) -> dict[bytes, str]:
    candidates = {
        path: source
        for path, source in sources.items()
        if re.search(r'First\("[a-z]+"\);', source)
        and re.search(r'"[a-z]+\[[a-z]+\]"', source)
        or re.search(r"\.(?:getParent|parent)\(\);\s*(?:\w+\+\+|\+\+\w+);", source)
    }
    if (
        not candidates
        or sum(len(s.encode()) for s in candidates.values()) > _BUDGET
        or not (parser := _parser())
    ):
        return {}
    found: dict[bytes, str] = {}
    for path, source in candidates.items():
        if "\\u" in source or "\r" in source.replace("\r\n", ""):
            return {}
        root = parser.parse(source.encode()).root_node
        if root.has_error:
            return {}
        owner = _type(catalog, path.rpartition("/")[2][:-5])
        for cls in _statements(root):
            if cls.type != "class_declaration":
                continue
            if (
                not owner
                or owner.path != path
                or _name(cls) != owner.name
                or not _matches_span(cls, owner)
            ):
                continue
            unit = _Unit(owner, root, cls, _body(cls), set())
            for method in unit.members:
                if (
                    method.type != "method_declaration"
                    or method.end_byte - method.start_byte > 8192
                ):
                    continue
                for key in _keys(method):
                    word = digest(key)
                    verified = unit.method(catalog, _name(method)) == method
                    found[word] = path if verified and word not in found else ""
    return found
