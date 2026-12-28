"""Find a reusable collection that a Python function filters for each caller."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import sentences, simple_report
from loom.file_lookups import _body, _function, _params
from loom.file_selection import _ordered_anchors, _separate_request
from loom.file_validators import _bindings

if TYPE_CHECKING:
    from loom.file_catalog import FileCatalog

_Terms = Callable[[str], Iterator[bytes]]
_STORE = re.compile(
    r"where (?:is|are) (?:the )?(?:(?:full|complete|entire|original|unfiltered) )?"
    r"([a-z]+(?: [a-z]+){0,2}) (?:cached|stored|saved|kept|retained)(?: for (?:later )?reuse)?"
)
_FILTER = re.compile(
    r"(?:an? |the )?([a-z]+) filter (?:runs|is applied|"
    r"(?:narrows|limits|restricts|reduces) (?:the )?(?:results?|output|list|collection))"
)
_COLLECTIONS = {"list", "collection", "results", "data", "items"}


class Site(NamedTuple):
    path: str
    subject: tuple[bytes, ...]
    facet: bytes


class Request(NamedTuple):
    subject: tuple[bytes, ...]
    facet: bytes

    def paths(self, sites: tuple[Site, ...]) -> tuple[str, ...]:
        paths = {s.path for s in sites if s.subject == self.subject and s.facet == self.facet}
        return tuple(paths) if len(paths) == 1 else ()


def _subject(report: str, terms: _Terms, facet: bytes) -> tuple[bytes, ...]:
    # A counted plural can describe the readers of the collection. Keep
    # its nouns in the check for a separate request.
    text = re.sub(
        r"^(?:two|three|several|multiple) ((?:[a-z]+ ){0,2}[a-z]+s) (?:read|access|view|fetch) ",
        r"The \1 use ",
        report,
        flags=re.I,
    )
    if not simple_report(text):
        return ()
    words = report.lower().split()
    hits = [i for i, word in enumerate(words) if tuple(terms(word)) == (facet,)]
    if len(hits) != 1:
        return ()
    i = hits[0]
    # In "tags of music entries" the collection follows the facet.
    # In "music entries by tag" it precedes it. The other side may
    # describe a different collection.
    after = words[i + 1 : i + 2] == ["of"]
    before = i > 0 and words[i - 1] == "by"
    if before == after:
        return ()
    if before:
        return tuple(terms(" ".join(words[: i - 1])))[-2:]
    return tuple(terms(" ".join(words[i + 2 :])))[:2]


def request(query: str, terms: _Terms) -> Request | None:
    """Bind the collection and the filter independently, even for an unnamed list."""
    if len(query) > 256 or "filter" not in query.lower() or "before" not in query.lower():
        return None
    parts = sentences(query)
    if not 1 <= len(parts) <= 2 or _ordered_anchors(query) or _separate_request(query):
        return None
    first, _, second = parts[-1].action.lower().partition(" before ")
    store = _STORE.fullmatch(first)
    by = _FILTER.fullmatch(second) or re.fullmatch(r"filtering by ([a-z]+)", second)
    if not store or not by or len(facet := tuple(terms(by[1]))) != 1:
        return None
    if len(parts) == 1:
        subject = tuple(terms(store[1]))
    else:
        report = parts[0]
        if (
            store[1] not in _COLLECTIONS
            or report.asked
            or not re.fullmatch("[A-Za-z ]+", report.text)
            or report.has("and", "or", "not", "never", "no", "only", "also", "then")
        ):
            return None
        subject = _subject(report.text, terms, facet[0])
    if len(subject) != 2 or subject[0] == subject[1] or facet[0] in subject:
        return None
    return Request(subject, facet[0])


def _refill(expr: ast.expr) -> str:
    """A miss must load the whole entry, with an empty collection as the default."""
    match expr:
        case ast.Call(
            ast.Attribute(ast.Name(source), "get" | "pop"), [ast.Constant(str()), ast.List([])], []
        ):
            return source
        case ast.IfExp(
            ast.Compare(ast.Constant(str() as key), [ast.In()], [ast.Name(source)]),
            ast.Call(ast.Attribute(ast.Name(mapping), "pop" | "get"), [ast.Constant(lookup)], [])
            | ast.Subscript(ast.Name(mapping), ast.Constant(lookup)),
            ast.List([]),
        ):
            return source if source == mapping and key == lookup else ""
    return ""


def _filters(expr: ast.expr, value: str, option: str) -> bool:
    match expr:
        case ast.Call(
            ast.Name("list"),
            [ast.Call(ast.Name("filter"), [ast.Lambda(args, test), ast.Name(data)], [])],
            [],
        ):
            if (
                len(args.args) != 1
                or args.defaults
                or args.vararg
                or args.kwarg
                or args.kwonlyargs
                or args.posonlyargs
            ):
                return False
            target = args.args[0].arg
        case ast.ListComp(
            ast.Name(item), [ast.comprehension(ast.Name(target), ast.Name(data), [test], 0)]
        ) if item == target:
            pass
        case _:
            return False
    match test:
        case ast.Compare(
            ast.Subscript(ast.Name(entry), ast.Constant(0)), [ast.In()], [ast.Name(keys)]
        ):
            return entry == target and data == value and keys == option and target != option
    return False


def _cache_filter(fn: ast.FunctionDef) -> str:
    """Follow the same local from the cache read through the miss and filtered return."""
    match _body(fn):
        case [
            ast.Assign([ast.Name(value)], ast.Attribute(ast.Name(owner), field)),
            ast.If(
                ast.Compare(ast.Name(check), [ast.Is()], [ast.Constant(None)]),
                [
                    ast.Assign([ast.Name(loaded)], refill),
                    ast.Assign([ast.Attribute(ast.Name(dest), attr)], ast.Name(saved)),
                ],
                [],
            ),
            ast.If(ast.Name(option), [ast.Assign([ast.Name(result)], filtered)], []),
            *tail,
            ast.Return(ast.Name(output)),
        ] if (
            value == check == loaded == saved == result == output
            and (owner, field) == (dest, attr)
            and len({owner, option, value}) == 3
        ):
            pass
        case _:
            return ""
    args = _params(fn)
    if (
        option not in args
        or value in args
        or _refill(refill) in {"", value, option}
        or not _filters(filtered, value, option)
    ):
        return ""
    if tail:
        match tail:
            case [
                ast.If(
                    ast.UnaryOp(ast.Not(), ast.Name(flag)),
                    [
                        ast.Return(
                            ast.ListComp(
                                ast.Subscript(ast.Name(item), ast.Constant(1)),
                                [ast.comprehension(ast.Name(target), ast.Name(source), [], 0)],
                            )
                        )
                    ],
                    [],
                )
            ] if source == value and target == item and flag in args and flag != option:
                pass
            case _:
                return ""
    names = _bindings(fn)
    return option if names[option] == 1 and not names["filter"] and not names["list"] else ""


def sites(
    catalog: FileCatalog, sources: Mapping[str, str], trees: dict[str, ast.Module], terms: _Terms
) -> tuple[Site, ...]:
    """Keep only hashed collection and parameter names from indexed functions."""
    found = []
    budget = 512 * 1024
    for path, source in sources.items():
        if not all(word in source for word in ("_filter", "None", "return", " in ")):
            continue
        budget -= len(source)
        if budget < 0:
            return ()
        try:
            if path not in trees:
                trees[path] = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return ()
        tree = trees[path]
        names = _bindings(tree)
        if names["*"] or names["list"] or names["filter"]:
            continue
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or not (option := _cache_filter(fn)):
                continue
            if names[fn.name] != 1 or _function(catalog, tree, path, fn.name) is not fn:
                continue
            if not (role := re.fullmatch(r"([a-z]+)_filter", option)):
                continue
            name = re.sub(r"^(?:read|fetch|load|list)_", "", fn.name)
            subject = tuple(terms(name))
            facet = tuple(terms(role[1]))
            if len(subject) == 2 and len(facet) == 1:
                found.append(Site(path, subject, facet[0]))
    return tuple(found)
