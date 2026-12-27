"""Corroborate both parts of a location request inside a single cross-file call."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import _COMMAND, sentences
from loom.file_selection import _EXCLUSION, _OTHER_INTENT, _locations, _ordered_anchors

if TYPE_CHECKING:
    from loom.file_catalog import FileCatalog

_Terms = Callable[[str], Iterator[bytes]]
_Words = frozenset[bytes]
_CUE = r"(?:where|what|which|how)"
_SECOND = re.compile(rf",? and (?={_CUE} )", re.I)
_FIRST = re.compile(rf"(?:(?:show|tell) me )?{_CUE} ", re.I)
_OTHER = re.compile(
    r"\b(?:not|no|never|without|unless|instead|or|except|only|neither|nor|excluding|"
    r"caller|callee|declaration|implementation|defines?|defined|references?|tests?|"
    r"before|after|then|another|else)\b|n['’]t\b",
    re.I,
)


_ACTION = re.compile(
    r"(?:(?:show|tell) me )?(?:what|which (?:helper|lookup|code|method|function|file)) ([a-z]+s)\b",
    re.I,
)


class _Request(NamedTuple):
    report: _Words
    first: _Words
    second: _Words
    first_verb: _Words
    second_verb: _Words


def _verb(step: str, terms: _Terms) -> _Words:
    if match := _ACTION.match(step):
        return frozenset(terms(match[1]))
    # A question can put the actor before the verb.
    if action := re.match(
        r"where does (?:a|an|the) (?:[a-z]+ ){1,3}?([a-z]+) (?:a|an|the|its|their) ", step, re.I
    ):
        return frozenset(terms(action[1]))
    return frozenset()


def _request(query: str, terms: _Terms) -> _Request | None:
    if len(query) > 256 or not _SECOND.search(query):
        return None
    parts = sentences(query)
    if (
        not parts
        or len(parts) > 2
        or (
            len(parts) > 1
            and (
                parts[0].asked
                or _COMMAND.match(parts[0].action)
                or parts[0].words[0].lower() in {"inspect", "review", "compare", "check", "list"}
                or _FIRST.match(parts[0].action)
            )
        )
        or _EXCLUSION.search(query)
        or _OTHER.search(parts[-1].action)
        or re.search(r"\b(?:not|never|no|or|except|without|unless|excluding)\b", query, re.I)
        or _OTHER_INTENT.search(query)
        or re.search(r"\b[A-Z]{2,}\b", query)
        or _ordered_anchors(query)
        or not re.fullmatch(r"[A-Za-z ,.'?-]+", query)
    ):
        return None
    steps = _SECOND.split(parts[-1].action)
    if len(steps) != 2 or not _FIRST.match(steps[0]):
        return None
    left, right = (frozenset(terms(txt)) for txt in steps)
    report = frozenset(terms(parts[0].text)) if len(parts) == 2 else frozenset()
    if min(len(left), len(right)) < 2 or not left - right or not right - left:
        return None
    return _Request(report, left, right, _verb(steps[0], terms), _verb(steps[1], terms))


def can_pair(catalog: FileCatalog, query: str, terms: _Terms) -> bool:
    if not catalog._links or not (req := _request(query, terms)):
        return False
    words = req.report | req.first | req.second
    return any(
        link.kind == "calls"
        and link.caller.path.endswith(".py")
        and not words.isdisjoint(terms(link.caller.name + " " + link.target.name))
        for link in catalog._links
    )


class _Span(NamedTuple):
    path: str
    names: _Words
    code: _Words
    text: _Words


class Handoff(NamedTuple):
    caller: _Span
    target: _Span


def _inspect(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, terms: _Terms
) -> tuple[_Words, set[str]]:
    """Keep source words and call names local to catalog construction."""
    code = []
    calls = set()
    # Only the constructor runs when a call targets a class. Nested definitions
    # and default arguments do not establish calls in the requested body.
    pending: list[ast.AST] = list(node.body)
    if isinstance(node, ast.ClassDef):
        pending = [
            s
            for fn in node.body
            if isinstance(fn, ast.FunctionDef) and fn.name == "__init__"
            for s in fn.body
        ]
    while pending:
        part = pending.pop()
        if isinstance(part, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        pending.extend(ast.iter_child_nodes(part))
        if isinstance(part, ast.Name):
            code.append(part.id)
        elif isinstance(part, ast.Attribute):
            code.append(part.attr)
        elif isinstance(part, ast.Call) and isinstance(part.func, (ast.Attribute, ast.Name)):
            code.append("request call")
            calls.add(part.func.attr if isinstance(part.func, ast.Attribute) else part.func.id)
        elif isinstance(part, ast.Raise):
            code.append("raise reject error")
    return frozenset(terms(" ".join(code))), calls


def handoffs(
    catalog: FileCatalog, sources: Mapping[str, str], trees: dict[str, ast.Module], terms: _Terms
) -> tuple[Handoff, ...]:
    """Bound total parse work and overlapping spans separately, without retaining syntax trees."""
    if not sources or not catalog._links:
        return ()
    links = [e for e in catalog._links if e.kind == "calls"]
    endpoints = {
        (d.path, d.start, d.end, d.name) for link in links for d in (link.caller, link.target)
    }
    paths = {k[0] for k in endpoints}
    if not paths <= sources.keys() or sum(len(sources[p]) for p in paths) > 1024 * 1024:
        return ()
    spans = {}
    budget = 384 * 1024
    for path in sorted(paths):
        try:
            tree = trees.get(path) or ast.parse(sources[path])
        except (ValueError, SyntaxError, OverflowError, RecursionError):
            return ()
        lines = sources[path].split("\n")
        declarations = list(tree.body)
        for node in declarations:
            if isinstance(node, ast.ClassDef):
                declarations.extend(node.body)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            key = (path, node.lineno, node.end_lineno, node.name)
            if key not in endpoints:
                continue
            snippet = "\n".join(lines[node.lineno - 1 : node.end_lineno])
            budget -= len(snippet)
            if budget < 0:
                return ()
            code, calls = _inspect(node, terms)
            spans[key] = (
                _Span(path, frozenset(terms(node.name)), code, frozenset(terms(snippet))),
                calls,
            )
    result = []
    for a, b in ((link.caller, link.target) for link in links):
        origin = spans.get((a.path, a.start, a.end, a.name))
        target = spans.get((b.path, b.start, b.end, b.name))
        if origin and target and b.name in origin[1]:
            result.append(Handoff(origin[0], target[0]))
    return tuple(result)


def _supports(a: _Span, b: _Span, req: _Request) -> bool:
    left, right = req.first, req.second
    first = left & a.text
    second = right & b.text
    if min(len(first), len(second)) < 2 or not first - right or not second - left:
        return False
    # The body must support each request, even if the name or a comment looks right.
    if a.code.isdisjoint(left - right) or b.code.isdisjoint(right - left):
        return False
    if req.first_verb - (a.code | a.names) or req.second_verb - (b.code | b.names):
        return False
    if len(first | second) < 6 or (a.names | b.names).isdisjoint(req.report | left | right):
        return False
    return not req.report or len(req.report & (a.text | b.text)) >= min(2, len(req.report))


def pair_paths(query: str, links: tuple[Handoff, ...], terms: _Terms) -> tuple[str, ...]:
    if not links or not (req := _request(query, terms)):
        return ()
    choices = {(a.path, b.path) for e in links for a, b in (e, e[::-1]) if _supports(a, b, req)}
    return _locations(query, choices.pop()) if len(choices) == 1 else ()
