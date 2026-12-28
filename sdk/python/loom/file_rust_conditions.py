"""Locate an operation controlled by the absence of an optional value or a second item."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING

from loom.file_intent import _COMMAND, _REPORT_REQUEST, _REPORT_START, location_request
from loom.file_rust import _code, _may_exit, _steps, ok_value
from loom.file_rust_reports import _INERT, _SCOPE, _library, _unary_call
from loom.file_selection import _EXCLUSION, _OTHER_INTENT, _root
from loom.file_stage_links import (
    _BUDGET,
    _LIB,
    _available,
    _conditional,
    _items,
    _parser,
    _text,
    _verified,
)

if TYPE_CHECKING:
    from tree_sitter import Node

    from loom.file_catalog import FileCatalog

_ROLE = r"(?:which|what) (?:function|method|file|check|code)"
_RENDERER = r"where does (?:the )?(?:formatter|renderer|printer)"
_CALLBACK = r"(?:(?:the|my|our|this) )?(?:(?:error|failure|fault) )?(?:callback|closure|factory)"
_SUPPLY = re.compile(rf"\b(?:i|we) (?:pass|supply|provide) (?:an? )?{_CALLBACK}\b")
_CALL = re.compile(
    rf"(?:(?:where (?:can (?:i|we) (?:confirm|verify|check|see) (?:that )?|is )?)"
    rf"(?:it|{_CALLBACK}) (?:is )?(?:runs?|called|invoked|evaluated|executed)|"
    rf"{_ROLE} (?:calls|runs|invokes|evaluates|executes) (?:it|{_CALLBACK})) "
    r"only (?:if|when) (?:the |an? )?(?:optional )?(?:value|option|result|input) "
    r"(?:is )?(?:none|absent|empty|missing)$"
)
_SINGLE = re.compile(r"\b(?:single|lone|one) ([a-z]+) (?:is )?unnumbered\b")
_DISPLAY = re.compile(
    rf"(?:{_RENDERER}|{_ROLE}) (?:decides?|determines?|checks?) (?:when|whether) to "
    r"(?:print|display|include|add|show|emit|render|write) (?:the |those |these )?numbers?"
)
_PLURAL = re.compile(
    rf"(?:{_RENDERER}|{_ROLE}) numbers? ([a-z]+) only (?:if|when) (?:there (?:are|is) )?"
    r"(?:multiple|several|more than one) ([a-z]+)(?: in the output)?"
)


def _background(report: str) -> bool:
    if not report:
        return True
    if _SCOPE.search(report) or not _REPORT_START.match(re.sub(r"^(?:for|when|with) ", "", report)):
        return False
    _, comma, tail = report.partition(",")
    if comma and ("," in tail or not (tail.startswith(" but ") or _SUPPLY.match(tail.lstrip()))):
        return False
    # The verbs in the observation can also introduce a second command.
    rest = _SUPPLY.sub("callback", report)
    rest = re.sub(r"\b(?:show|print|display) (?:a |the )?number\b", "number", rest)
    return not (_COMMAND.search(rest) or _REPORT_REQUEST.search(rest))


def request(catalog: FileCatalog, query: str) -> str | None:
    if not _library(catalog) or not (ask := location_request(query)):
        return None
    report, action = ask.report.lower(), ask.action.lower()
    text = report + " " + action
    if (
        not re.fullmatch(r"[a-zA-Z ,]+", text)
        or not _background(report)
        or _EXCLUSION.search(text)
        or _OTHER_INTENT.search(text)
        or re.search(
            r"\b(?:and|or|then|not|no|never|before|after|unless|caller)\b",
            text,
        )
        or re.search(
            "[A-Z]", re.sub(r"\b(?:I|Option|None)\b", "", ask.report[1:] + " " + ask.action[1:])
        )
    ):
        return None
    if _CALL.fullmatch(action):
        if (
            re.search(r"\boption(?:al)?\b", text)
            and re.search(r"\b(?:error|failure|fault)\b", text)
            and ((not report and re.search(rf"\b{_CALLBACK}\b", action)) or _SUPPLY.search(report))
        ):
            return "missing"
        return None
    if m := _SINGLE.search(report):
        if not re.search(rf"\bnumber (?:for|beside|on|next to) (?:each|every) {m[1]}\b", report):
            return None
        if not _DISPLAY.fullmatch(action):
            return None
    elif report or not (m := _PLURAL.fullmatch(action)) or _root(m[1]) != _root(m[2]):
        return None
    return ("debug:" if re.search(r"\bdebug\b", text) else "number:") + _root(m[1])


def can_check(catalog: FileCatalog, query: str) -> bool:
    return bool(request(catalog, query) and _parser() is not None)


def _lazy(fn: Node, steps: list[Node]) -> bool:
    if len(steps) != 1 or steps[0].type != "match_expression":
        return False
    match = steps[0]
    params = _steps(fn.child_by_field_name("parameters"))
    if (
        len(params) != 2
        or _text(params[0]) != "self"
        or _text(match.child_by_field_name("value")) != "self"
        or not (pattern := params[1].child_by_field_name("pattern"))
        or pattern.type != "identifier"
        or not (ty := params[1].child_by_field_name("type"))
        or ty.type != "type_identifier"
    ):
        return False
    name, kind = _text(pattern), _text(ty)
    if not any(
        re.match(rf"{kind}:FnOnce\(\)->\w+", _code(bound))
        for clause in fn.named_children
        if clause.type in {"type_parameters", "where_clause"}
        for bound in _steps(clause)
    ):
        return False
    arms = _steps(match.child_by_field_name("body"))
    # An attribute can compile out either arm. Require just a pattern and value.
    if len(arms) != 2 or any(arm.type != "match_arm" or len(_steps(arm)) != 2 for arm in arms):
        return False
    if _code(arms[0].child_by_field_name("pattern")) == "None":
        arms.reverse()
    success, missing = arms
    if (
        not (result := success.child_by_field_name("value"))
        or not (item := ok_value(result))
        or item.type != "identifier"
        or not re.fullmatch(
            rf"Some\s*\(\s*{_text(item)}\s*\)", _text(success.child_by_field_name("pattern"))
        )
    ):
        return False
    if _code(missing.child_by_field_name("pattern")) != "None":
        return False
    error = _unary_call(missing.child_by_field_name("value"))
    if not error or error[0] != "Err":
        return False
    # The callback must be evaluated directly or as the first constructor argument.
    value = error[1]
    return value.type == "call_expression" and bool(
        re.fullmatch(rf"{name}\(\)|\w+(?:::\w+)*\({name}\(\)(?:,\w+!\(\))?\)", _code(value))
    )


def _writes_number(loop: Node, flag: str, stream: str) -> bool:
    parts = re.fullmatch(r"\((\w+),\s*(\w+)\)", _text(loop.child_by_field_name("pattern")))
    if not parts:
        return False
    index, item = parts.groups()
    steps = _steps(loop.child_by_field_name("body"))
    if steps and _code(steps[0]) == f"writeln!({stream})?":
        steps.pop(0)
    if len(steps) != 2 or steps[0].type != "let_declaration":
        return False
    binding, write = steps
    writer = _text(binding.child_by_field_name("pattern"))
    value = binding.child_by_field_name("value")
    if (
        not value
        or value.type != "struct_expression"
        or not writer.isidentifier()
        or len({flag, index, item, stream, writer}) != 5
        or _code(write) != f'write!({writer},"{{}}",{item})?'
    ):
        return False
    # A conditional field can be absent at compile time. Another initializer
    # can exit before the write, so account for the entire struct literal.
    names: set[str] = set()
    numbered = connected = False
    for field in _steps(value.child_by_field_name("body")):
        name = _text(field.child_by_field_name("field")).removeprefix("r#")
        init = field.child_by_field_name("value")
        if (
            field.type != "field_initializer"
            or len(_steps(field)) != 2
            or not init
            or not name
            or name in names
        ):
            return False
        names.add(name)
        if name in {"index", "number", "position", "ordinal"}:
            if numbered or _code(init) != f"if{flag}{{Some({index})}}else{{None}}":
                return False
            numbered = True
        elif _text(init) == stream and not connected:
            connected = True
        elif init.type != "boolean_literal":
            return False
    return connected and numbered


def _heading(step: Node, stream: str) -> bool:
    return bool(re.fullmatch(rf'write!\({stream},"[^"]*"(?:,\w+)?\)\?', _code(step)))


def _numbered(fn: Node, steps: list[Node]) -> str:
    params = _steps(fn.child_by_field_name("parameters"))
    if not params or not re.fullmatch(
        r"&mut(?:fmt::)?Formatter(?:<[^>]+>)?", _code(params[-1].child_by_field_name("type"))
    ):
        return ""
    stream = _text(params[-1].child_by_field_name("pattern"))
    if not stream.isidentifier():
        return ""
    for step in steps:
        if step.type != "if_expression":
            if _heading(step, stream):
                continue
            binding = _text(step.child_by_field_name("pattern"))
            if (
                step.type != "let_declaration"
                or not binding.isidentifier()
                or binding == stream
                or _may_exit(step)
            ):
                return ""
            continue
        cond = _text(step.child_by_field_name("condition"))
        head = re.fullmatch(r"let\s+Some\((\w+)\)\s*=\s*\w+\.(\w+)\(\)", cond)
        if not head:
            if cond != f"{stream}.alternate()" or step.child_by_field_name("alternative"):
                return ""
            continue
        # The presence of a successor must be tested on the first item itself.
        item, next_method = head.groups()
        body = _steps(step.child_by_field_name("consequence"))
        if body and _heading(body[0], stream):
            body.pop(0)
        if len(body) != 2 or body[0].type != "let_declaration" or body[1].type != "for_expression":
            return ""
        guard, loop = body
        flag = _text(guard.child_by_field_name("pattern"))
        if (
            flag.isidentifier()
            and item not in {flag, stream}
            and _code(guard.child_by_field_name("value")) == f"{item}.{next_method}().is_some()"
            and re.fullmatch(
                rf"\w+(?:::\w+)*\({item}\)\.enumerate\(\)", _code(loop.child_by_field_name("value"))
            )
            and _writes_number(loop, flag, stream)
        ):
            return _root(item)
        return ""
    return ""


def _conditions(root: Node) -> Iterator[tuple[str, str, Node]]:
    for impl in _items(root, trusted=_INERT):
        if (
            impl.type != "impl_item"
            or not (body := impl.child_by_field_name("body"))
            or _conditional(body)
        ):
            continue
        ty = _code(impl.child_by_field_name("type"))
        owner = ty.partition("<")[0]
        for fn in _items(body, trusted=_INERT):
            if fn.type != "function_item" or fn.end_byte - fn.start_byte > 8192:
                continue
            steps = _steps(fn.child_by_field_name("body"))
            if re.fullmatch(r"Option<\w+>", ty) and _lazy(fn, steps):
                yield "missing", owner, fn
            if item := _numbered(fn, steps):
                yield "number:" + item, owner, fn
                if (
                    "debug" in _text(fn.child_by_field_name("name")).split("_")
                    or _text(impl.child_by_field_name("trait")) == "Debug"
                ):
                    yield "debug:" + item, owner, fn


def sites(
    catalog: FileCatalog,
    library: Node | None,
    sources: Mapping[str, str],
    digest: Callable[[str], bytes],
) -> dict[bytes, str | None]:
    if not library or not _available(library) or not (parser := _parser()):
        return {}
    modules = {
        f"src/{_text(item.child_by_field_name('name'))}.rs"
        for item in _items(library)
        if item.type == "mod_item" and not item.child_by_field_name("body")
    }
    result: dict[bytes, str | None] = {}
    remaining = _BUDGET - library.end_byte
    for path, source in sources.items():
        if (
            "None" not in source
            or "Some" not in source
            or not ("FnOnce" in source or "enumerate" in source)
        ):
            continue
        if path == _LIB:
            scope, root = "crate::", library
        elif path in modules:
            data = source.encode()
            remaining -= len(data)
            if remaining < 0:
                return {}
            scope, root = f"crate::{path[4:-3]}::", parser.parse(data).root_node
            if not _available(root):
                return {}
        else:
            continue
        for key, owner, fn in _conditions(root):
            name = _text(fn.child_by_field_name("name"))
            rows = [
                r
                for r in catalog._owners.get(name, ())
                if r.qualified == scope + owner + "::" + name
            ]
            token = digest(key)
            result[token] = (
                path
                if token not in result and len(rows) == 1 and _verified(fn, rows[0], path)
                else None
            )
    return result
