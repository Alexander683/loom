"""Find two named Python classes when the first operation constructs the second."""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from hashlib import sha256
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import paired_locations
from loom.file_links import Link
from loom.file_selection import _OTHER_INTENT, _locations
from loom.file_validators import _bindings, _member

if TYPE_CHECKING:
    from loom.file_catalog import FileCatalog, _Declaration

_Terms = Callable[[str], Iterator[bytes]]
_Words = frozenset[bytes]
_STEP = re.compile(r"(?i:where) (does )?(the )?([A-Z][A-Za-z]+) ([a-z ]+)")
_OTHER = re.compile(
    r"\b(?:not|never|cannot|no|neither|nor|unless|or|only|also|but|then|instead|without|"
    r"where|which|what|who|why|how|show|find|locate|caller|callee|plus|alongside|"
    r"including|as well as|(?:along|together) with|in addition to)\b"
)


class _Action(NamedTuple):
    name: str
    base: bytes
    words: _Words
    required: _Words


def _action(step: str, terms: _Terms) -> _Action | None:
    match = _STEP.fullmatch(step)
    if not match or "  " in step or _OTHER_INTENT.search(step) or _OTHER.search(match[4]):
        return None
    auxiliary, article, name, operation = match.groups()
    first, _, rest = operation.partition(" ")
    base = ""
    if article:
        # In "does the Reader manager ..." the subject could be the manager.
        # Only accept a noun between a class name and an inflected verb.
        if auxiliary:
            return None
        base = first
        first, _, rest = rest.partition(" ")
    if not rest or first in ("is", "was", "gets", "has") or not (auxiliary or first.endswith("s")):
        return None
    # Spell out Python's short type names only once per concept.
    types = {"dictionary": "dict", "integer": "int", "boolean": "bool", "string": "str"}
    rest = " ".join(types.get(word, word) for word in rest.split())
    operation = first + " " + rest
    required: _Words = frozenset()
    if " and " in operation:
        # Two final objects can share the operation. Both need evidence.
        pair = re.search(r"\b([a-z]+) and ([a-z]+)$", operation)
        if not pair or operation.count(" and ") != 1:
            return None
        required = frozenset(terms(pair[1] + " " + pair[2]))
        if len(required) != 2:
            return None
    # A second noun in the same clause can share a word with the other
    # class name. Only the current subject is automatic evidence.
    words = frozenset(terms(operation)).difference(terms(name), terms(base))
    if len(frozenset(terms(rest)) & words) < 2:
        return None
    return _Action(name, sha256(base.encode()).digest() if base else b"", words, required)


class _Construction(NamedTuple):
    owner: _Declaration
    link: Link


def _constructions(catalog: FileCatalog) -> Iterator[_Construction]:
    for link in catalog._links:
        caller, target = link.caller, link.target
        if (
            link.kind != "calls"
            or caller.kind not in ("method", "function")
            or target.kind != "class"
        ):
            continue
        path, _, name = caller.qualified.rpartition("::")[0].rpartition("::")
        owners = catalog._owners.get(name, ())
        if (
            len(owners) == 1
            and owners[0].kind == "class"
            and catalog._owners.get(target.name) == (target,)
            and owners[0].path == caller.path
            and path == caller.path[:-3].replace("/", ".")
            and caller.qualified == owners[0].qualified + "::" + caller.name
            and target.qualified == target.path[:-3].replace("/", ".") + "::" + target.name
        ):
            yield _Construction(owners[0], link)


def _candidates(catalog: FileCatalog) -> list[tuple[_Construction, list[_Declaration]]]:
    """Use the same limits before asking for source and before parsing it."""
    constructions = list(_constructions(catalog))
    if not constructions or len(constructions) > 64:
        return []
    paths = {d.path for owner, link in constructions for d in (owner, link.target)}
    if sum(m.size_bytes or 0 for m in catalog._modules if m.path in paths) > 256 * 1024:
        return []
    targets = {link.target.qualified: link.target for _, link in constructions}
    members: dict[str, list[_Declaration]] = {}
    for rows in catalog._owners.values():
        for row in rows:
            name, _, leaf = row.qualified.rpartition("::")
            target = targets.get(name)
            if (
                target
                and row.kind in ("method", "function")
                and leaf == row.name
                and row.path == target.path
                and target.start < row.start <= row.end <= target.end
            ):
                members.setdefault(name, []).append(row)
    # _member checks the class namespace for each method.
    return [
        (site, methods)
        for site in constructions
        if (methods := members.get(site.link.target.qualified)) and len(methods) <= 128
    ]


def subjects(catalog: FileCatalog, query: str, terms: _Terms) -> tuple[_Action, _Action] | None:
    if not catalog._links or not (pair := paired_locations(query)) or pair.report:
        return None
    left, right = _action(pair.first, terms), _action(pair.second, terms)
    if (
        not left
        or not right
        or right.base
        or not (left.words - right.words and right.words - left.words)
    ):
        return None
    if any(
        owner.name == left.name
        and link.target.name == right.name
        and _locations(query, (owner.path, link.target.path))
        for (owner, link), _ in _candidates(catalog)
    ):
        return left, right
    return None


class Site(NamedTuple):
    source: _Construction
    bases: frozenset[bytes]
    caller: _Words
    methods: tuple[_Words, ...]


def _identifiers(fn: ast.FunctionDef, terms: _Terms, target: str = "") -> _Words:
    """The class name, comments and literals cannot explain the requested work."""
    pending: list[ast.AST] = list(fn.body)
    identifiers = set()
    called = False
    while pending:
        node = pending.pop()
        if sys.version_info >= (3, 12) and isinstance(node, ast.TypeAlias):
            continue
        if isinstance(node, ast.AnnAssign):
            # Local annotations do not execute, even if they contain calls.
            if node.value is not None:
                pending.append(node.value)
            continue
        if isinstance(node, ast.If):
            if isinstance(node.test, ast.Constant):
                pending.extend(node.body if node.test.value else node.orelse)
                continue
            if (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING") or (
                isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING"
            ):
                continue
        if isinstance(node, (ast.Lambda, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            return frozenset()
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == target
        ):
            called = True
        if isinstance(node, ast.Name) and node.id != target and isinstance(node.ctx, ast.Load):
            identifiers.add(node.id)
        if isinstance(node, ast.Attribute):
            identifiers.add(node.attr)
        pending.extend(ast.iter_child_nodes(node))
    if target and not called:
        return frozenset()
    return frozenset(term for word in identifiers for term in terms(word))


def _direct_import(tree: ast.Module, link: Link) -> bool:
    name = link.target.name
    bindings = _bindings(tree)
    if bindings[name] != 1 or bindings["*"]:
        return False
    module = link.target.path[:-3].replace("/", ".")
    package = link.caller.path[:-3].replace("/", ".").rpartition(".")[0]
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if not any(a.name == name and not a.asname for a in node.names):
            continue
        if node.level:
            return node.level == 1 and module == package + "." + node.module
        return module == node.module or module == "src." + node.module
    return False


def sites(
    catalog: FileCatalog, sources: Mapping[str, str], trees: dict[str, ast.Module], terms: _Terms
) -> tuple[Site, ...]:
    if not sources or not catalog._links:
        return ()
    candidates = _candidates(catalog)
    paths = {d.path for (owner, link), _ in candidates for d in (owner, link.target)}
    for path in paths:
        if path not in trees:
            try:
                trees[path] = ast.parse(sources[path])
            except (SyntaxError, ValueError, OverflowError, RecursionError):
                return ()
    found = []
    methods: dict[_Declaration, tuple[_Words, ...]] = {}
    for site, rows in candidates:
        owner, link = site
        target = link.target
        tree = trees[owner.path]
        member = _member(tree, owner, link.caller)
        if not member or not _direct_import(tree, link) or _bindings(tree)[owner.name] != 1:
            continue
        cls, fn = member
        if sys.version_info >= (3, 12) and any(
            getattr(p, "name", None) == target.name for p in (*cls.type_params, *fn.type_params)
        ):
            continue
        names = _bindings(trees[target.path])
        if _bindings(fn)[target.name] or names[target.name] != 1 or names["*"]:
            continue
        caller = _identifiers(fn, terms, target.name)
        if not caller:
            continue
        if target not in methods:
            methods[target] = tuple(
                _identifiers(body[1], terms)
                for row in rows
                if (body := _member(trees[target.path], target, row))
            )
        bases = frozenset(
            sha256(b.id.lower().encode()).digest() for b in cls.bases if isinstance(b, ast.Name)
        )
        found.append(Site(site, bases, caller, methods[target]))
    return tuple(found)


def paths(actions: tuple[_Action, _Action], evidence: tuple[Site, ...]) -> tuple[str, ...]:
    left, right = actions

    def supports(action: _Action, other: _Action, code: _Words) -> bool:
        hits = action.words & code
        return len(hits) >= 2 and bool(hits - other.words) and action.required <= hits

    for site in evidence:
        owner, link = site.source
        if (
            owner.name == left.name
            and link.target.name == right.name
            and (not left.base or left.base in site.bases)
            and supports(left, right, site.caller)
            and any(supports(right, left, code) for code in site.methods)
        ):
            return owner.path, link.target.path
    return ()
