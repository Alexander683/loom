"""Corroborate a reported behavior in a Rust library's root source."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from loom.file_behaviors import _observation
from loom.file_intent import sentences, simple_report
from loom.file_rust import _may_exit
from loom.file_selection import _locations, _requested_count
from loom.file_stage_links import (
    _BUDGET,
    _LIB,
    ModuleLoader,
    _conditional,
    _constant_branch,
    _items,
    _parser,
    _text,
    _verified,
)

if TYPE_CHECKING:
    from tree_sitter import Node

    from loom.file_catalog import FileCatalog, _Declaration

_Terms = Callable[[str], Iterator[bytes]]
_Words = frozenset[bytes]
_EXTRA = re.compile(
    r"\b(?:and|or|then|plus|both|two|all|more|another|other|second|also|together|alongside|"
    r"trace|list|find|show|locate|including|explain|separate|different|instead|"
    r"functions|files|paths|methods?|modules|packages?|(?:sub)?(?:folders?|dirs?|director(?:y|ies))|"
    r"under|within|inside|outside|tests?|examples?)\b",
    re.I,
)


class Site(NamedTuple):
    declaration: _Declaration
    body: _Words
    calls: _Words


class Report(NamedTuple):
    observation: str
    question: str
    facts: _Words
    action: bytes
    function: _Declaration

    def supports(self, sites: tuple[Site, ...]) -> bool:
        return any(
            site.declaration is self.function
            and self.action in site.calls
            and len(site.body & self.facts) >= 2
            for site in sites
        )


def _library(catalog: FileCatalog) -> bool:
    # Only parse the library root. Sibling files still compete in the ranking.
    files = catalog._modules
    return (
        2 <= len(files) <= 32
        and all(m.path.endswith(".rs") and m.path != "src/lib/mod.rs" for m in files)
        and any(
            m.path == _LIB and m.size_bytes is not None and 0 < m.size_bytes <= _BUDGET
            for m in files
        )
    )


def request(catalog: FileCatalog, query: str, terms: _Terms) -> Report | None:
    if not _library(catalog) or not (parts := _observation(query, terms)):
        return None
    pieces = sentences(query)
    if (
        len(pieces) != 2
        or not simple_report(pieces[0].text)
        or _EXTRA.search(pieces[1].text)
        or "  " in query
        or _requested_count(query)
        or not _locations(query, (_LIB,))
    ):
        return None
    report, ask, _ = parts
    facts = report - ask
    # Only the leading action can bind the function. Matching a later noun
    # such as a parcel in a request to redirect a parcel is insufficient.
    action = next(terms(pieces[1].action), None)
    if len(facts) < 2 or not action or action in report:
        return None
    function = None
    for name, rows in catalog._owners.items():
        if action not in terms(name):
            continue
        for row in rows:
            if row.kind != "function":
                continue
            if (
                function is not None
                or len(rows) != 1
                or row.path != _LIB
                or row.tier != "treesitter"
                or not 0 < row.start <= row.end
                or not re.fullmatch(
                    r"crate::(?:[A-Za-z_]\w*::)?" + re.escape(row.name), row.qualified
                )
            ):
                return None
            function = row
    if function is None or _parser() is None:
        return None
    return Report(pieces[0].text, pieces[1].action, facts, action, function)


# Code generation or a conditional build may remove the declaration.
_INERT = ("#[inline]", "#[inline(always)]", "#[inline(never)]", "#[cold]", "#[doc(hidden)]")


def _functions(root: Node) -> Iterator[tuple[str, Node]]:
    for item in _items(root, trusted=_INERT):
        if item.type == "function_item":
            yield "crate::", item
        if (
            item.type != "mod_item"
            or not (body := item.child_by_field_name("body"))
            or _conditional(body)
        ):
            continue
        owner = _text(item.child_by_field_name("name"))
        if not owner.isidentifier() or owner in {"test", "tests"}:
            continue
        for child in _items(body, trusted=_INERT):
            if child.type == "function_item":
                yield "crate::" + owner + "::", child


def _statement(statement: Node, terms: _Terms) -> tuple[_Words, _Words]:
    words: set[bytes] = set()
    calls: set[bytes] = set()
    pending = [statement]
    while pending:
        part = pending.pop()
        if part.type in ("attribute_item", "inner_attribute_item") or _constant_branch(part):
            return frozenset(), frozenset()
        if (
            part.is_extra
            or part.type.endswith(("_item", "_literal"))
            or part.type
            in (
                "closure_expression",
                "macro_invocation",
                "token_tree",
                "async_block",
            )
        ):
            continue
        if part.type == "call_expression" and (target := part.child_by_field_name("function")):
            if target.type == "scoped_identifier":
                target = target.child_by_field_name("name")
            elif target.type == "field_expression":
                target = target.child_by_field_name("field")
            if target and target.type in ("identifier", "field_identifier"):
                calls.update(terms(_text(target)))
        if part.type in ("identifier", "field_identifier"):
            words.update(terms(_text(part)))
        else:
            pending.extend(part.named_children)
    return frozenset(words), frozenset(calls)


def sites(
    catalog: FileCatalog, sources: Mapping[str, str], load: ModuleLoader | None, terms: _Terms
) -> tuple[Site, ...]:
    if not _library(catalog):
        return ()
    if load:
        module = load("lib")
        if not module:
            return ()
        root = module.root
    else:
        # A package too large to traverse can still have a small root.
        if not (parser := _parser()):
            return ()
        root = parser.parse(sources[_LIB].encode()).root_node
        if root.has_error or root.descendant_count > 20_000 or _conditional(root):
            return ()
    found = []
    for scope, fn in _functions(root):
        name = _text(fn.child_by_field_name("name"))
        rows = catalog._owners.get(name, ())
        if len(rows) != 1 or rows[0].qualified != scope + name or not _verified(fn, rows[0], _LIB):
            continue
        body = fn.child_by_field_name("body")
        if not body or any(
            n.type in ("attribute_item", "inner_attribute_item") for n in body.named_children
        ):
            continue
        # Separate statements can refer to unrelated operations.
        for statement in body.named_children:
            words, calls = _statement(statement, terms)
            if calls and len(words) >= 3:
                found.append(Site(rows[0], words, calls))
            if _may_exit(statement):
                break
    return tuple(found)
