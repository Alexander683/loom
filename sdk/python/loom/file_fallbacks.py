"""Follow a Java fallback to a bounded read of the same input."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, NamedTuple

from loom.file_endpoints import (
    _BUDGET,
    _FORWARD,
    _MAX_FILE,
    _imports,
    _matches_span,
    _parser,
    _statements,
    _text,
    _type,
    _walk,
)
from loom.file_intent import sentences
from loom.file_selection import _OTHER_INTENT, _locations, _parts, _root, _spelling

if TYPE_CHECKING:
    from tree_sitter import Node, Parser

    from loom.file_catalog import FileCatalog, _Declaration

_RETRY = re.compile(
    r"[Ww]here does (?:the )?([a-z]+) (?:fall back to|switch to|use|try) "
    r"([A-Z]\w*(?:[ -]\d+)?) (?:when|if|after) (?:the )?(?:configured )?([a-z]+) fails?"
)
_DROP = re.compile(
    r"(?:(?:are|is) (?:the )?(?:extra|excess|surplus|remaining) ([a-z]+) "
    r"(?:discarded|dropped|skipped|ignored)|"
    r"does it (?:drop|discard|skip|ignore) (?:the )?(?:extra|excess|surplus|remaining) ([a-z]+))"
)
_AMOUNT = "zero one two three four five six seven eight nine ten eleven twelve".split()
_WIDTH = re.compile(
    r"(?:[Aa]n?|[Tt]he) [a-z]+ (?:containing|with) (\w+) (?:([a-z]+) )?([a-z]+) "
    r"(?:is (?:cut short|truncated|clipped)|loses (?:data|precision))"
    r"(?: when (?:I|we) ([a-z]+) it as (?:an? )?([A-Z]\w+))?"
)


class _Request(NamedTuple):
    target: str
    role: str
    attempts: str
    unit: str
    amount: int = 0
    field: str = ""
    result: str = ""


def _request(catalog: FileCatalog, query: str) -> _Request | None:
    parts = sentences(query)
    if len(parts) not in (1, 2) or _OTHER_INTENT.search(query):
        return None
    left, _, right = parts[-1].action.partition(" and where ")
    start, end = _RETRY.fullmatch(left.removesuffix(",")), _DROP.fullmatch(right)
    if not start or not end:
        return None
    role, name, attempts = start.groups()
    # Keep a protocol number with its name, including when prose separates them.
    prefix = re.sub("[ -]", "", name)
    if len(prefix) < 3:
        return None
    targets = [
        n
        for n, rows in catalog._owners.items()
        if n.startswith(prefix)
        and (n == prefix or n[len(prefix)].isupper())
        and any(r.kind == "class" and r.path.endswith(".java") for r in rows)
    ]
    if len(targets) != 1 or not _type(catalog, targets[0]):
        return None
    request = _Request(targets[0], _root(role), _root(attempts), _root(end[1] or end[2]))
    if len(parts) == 1:
        return request
    if parts[0].asked or not (report := _WIDTH.fullmatch(parts[0].text)):
        return None
    number, field, unit, verb, result = report.groups()
    if _root(unit) != request.unit or (verb and _root(verb) != _root(role.removesuffix("er"))):
        return None
    count = _AMOUNT.index(number) if number in _AMOUNT else int(number) if number.isdigit() else 0
    if not count:
        return None
    return request._replace(
        amount=count, field=_root((field or "").removesuffix("al")), result=result or ""
    )


def can_retry(catalog: FileCatalog, query: str, paths: tuple[str, ...]) -> bool:
    return bool(
        len(paths) >= 2
        and " and where " in query
        and _request(catalog, query)
        and _locations(query, paths[:2])
        and _parser() is not None
    )


class Fallback(NamedTuple):
    paths: tuple[str, str]
    owner: str
    actor: frozenset[bytes]
    attempts: frozenset[bytes]
    result: bytes
    unit: bytes
    field: bytes
    width: int


def fallback_paths(
    catalog: FileCatalog,
    query: str,
    sites: tuple[Fallback, ...],
    digest: Callable[[str], bytes],
) -> tuple[str, ...]:
    if not sites or not (ask := _request(catalog, query)):
        return ()
    pairs = [
        site.paths
        for site in sites
        if site.owner == ask.target
        and digest(ask.role) in site.actor
        and digest(ask.attempts) in site.attempts
        and digest(ask.unit) == site.unit
        and (not ask.field or digest(ask.field) == site.field)
        and (not ask.result or digest(ask.result) == site.result)
        and (not ask.amount or ask.amount > site.width)
    ]
    return _locations(query, pairs[0]) if len(pairs) == 1 else ()


class _Class(NamedTuple):
    node: Node
    imports: dict[str, str]
    methods: dict[str, Node]


def _name(node: Node) -> str:
    return _text(node.child_by_field_name("name"))


def _body(node: Node) -> list[Node]:
    return _statements(node.child_by_field_name("body"))


def _class(catalog: FileCatalog, root: Node, row: _Declaration) -> _Class | None:
    """Keep only unambiguous top-level methods with the exact indexed spans."""
    imports = {"String": "java.lang.String"}
    types = []
    for item in _statements(root):
        if item.type == "import_declaration":
            match = re.fullmatch(r"import ([\w.]+\.(\w+));", _text(item))
            if not match or match[2] in imports or match[2] == "Math":
                return None
            imports[match[2]] = match[1]
        elif item.type != "package_declaration":
            types.append(item)
    if root.has_error or len(types) != 1:
        return None
    cls = types[0]
    if (
        cls.type != "class_declaration"
        or _name(cls) != row.name
        or "public" not in {n.type for n in cls.children[0].children}
        or not _matches_span(cls, row)
        or cls.child_by_field_name("interfaces")
    ):
        return None
    # Fields, parameters and nested types may shadow a static receiver.
    names = {"Math", "String", row.name}
    for node in _walk(cls):
        if node == cls or node.type in {"constructor_declaration", "method_invocation"}:
            continue
        if _name(node) in names or (
            node.type == "type_parameter" and _text(node).split()[0] in names
        ):
            return None
    members = [n for n in _body(cls) if n.type == "method_declaration"]
    counts = Counter(map(_name, members))
    methods = {}
    for method in members:
        name = _name(method)
        if counts[name] != 1:
            continue
        rows = [
            d for d in catalog._owners.get(name, ()) if d.qualified == row.qualified + "." + name
        ]
        if (
            len(rows) == 1
            and rows[0].kind == "function"
            and rows[0].tier == "treesitter"
            and rows[0].path == row.path
            and _matches_span(method, rows[0])
        ):
            methods[name] = method
    return _Class(cls, imports, methods)


def _retry(loop: Node, value: str) -> str:
    """A successful attempt returns. Only a caught failure goes on to the next attempt."""
    if loop.type == "synchronized_statement":
        body = _body(loop)
        if len(body) != 1:
            return ""
        loop = body[0]
    if loop.type != "enhanced_for_statement":
        return ""
    receiver = _name(loop)
    items = _text(loop.child_by_field_name("value"))
    steps = _body(loop)
    if not items.isidentifier() or not steps or steps[-1].type != "try_statement":
        return ""
    call, *handlers = _statements(steps[-1])
    if not handlers or handlers[0].type != "catch_clause":
        return ""
    if len(steps) == 2 and len(handlers) == 2 and handlers[1].type == "finally_clause":
        saved = re.fullmatch(rf"\w+ (\w+) = {receiver}\.\w+\(\);", _text(steps[0]))
        if not saved or not re.fullmatch(
            rf"finally\s*\{{\s*{receiver}\.\w+\({saved[1]}\);\s*\}}", _text(handlers[1])
        ):
            return ""
    elif len(steps) != 1 or len(handlers) != 1:
        return ""
    actions = _statements(call)
    if (
        _body(handlers[0])
        or len(actions) != 1
        or not re.fullmatch(rf"return {receiver}\.\w+\({value}\);", _text(actions[0]))
    ):
        return ""
    return items


def _attempt(method: Node, target: str) -> tuple[str, str, str] | None:
    parameters = _text(method.child_by_field_name("parameters"))
    actor = re.fullmatch(r"\((\w+) (\w+)\)", parameters)
    steps = _body(method)
    if not actor or len(steps) != 3:
        return None
    read, loop, last = steps
    value = re.fullmatch(rf"String (\w+) = {actor[2]}\.\w+\(\);", _text(read))
    if not value or not (attempts := _retry(loop, value[1])):
        return None
    if last.type == "try_statement":
        handlers = _statements(last)
        if len(handlers) != 2 or handlers[1].type != "catch_clause":
            return None
        statements = _statements(handlers[0])
        failure = _body(handlers[1])
        if len(statements) != 1 or len(failure) != 1 or failure[0].type != "throw_statement":
            return None
        last = statements[0]
    call = _FORWARD.fullmatch(_text(last))
    if call and call[1] == target and call[3] == value[1]:
        return actor[1], attempts, call[2]
    return None


def _static(method: Node, result: str, state: str = "") -> re.Match[str] | None:
    modifiers = {c.type for c in method.children[0].children}
    if (
        "static" not in modifiers
        or ("public" not in modifiers and not state)
        or _text(method.child_by_field_name("type")) != result
        or method.child_by_field_name("type_parameters")
    ):
        return None
    suffix = rf", {state} \w+" if state else ""
    return re.fullmatch(
        rf"\(String (\w+){suffix}\)", _text(method.child_by_field_name("parameters"))
    )


# Match three adjacent statements, omitting only comments between them.
_RANGE = re.compile(
    r"int (?P<stop>\w+) = (?P<scan>\w+)\((?P<value>\w+), (?P<cursor>\w+)(?: \+ 1)?\); "
    r"int (?P<bound>\w+) = Math\.min\((?P=stop), (?P=cursor) \+ (?P<width>[1-9]\d{0,7})\); "
    r"\w+ (?P<field>\w+) = \w+\((?P=value), (?P=cursor), (?P=bound)\);"
)


def _advanced(read: re.Match[str], steps: list[Node]) -> bool:
    """A switch may use the shorter length before the cursor skips the whole range."""
    cursor, stop = read["cursor"], read["stop"]
    i = 0
    if steps[0].type == "local_variable_declaration" and re.fullmatch(r"\w+ \w+;", _text(steps[0])):
        i += 1
    if i < len(steps) and steps[i].type == "switch_expression":
        switch = steps[i]
        if _text(switch.child_by_field_name("condition")) != f"({read['bound']} - {cursor})":
            return False
        body = switch.child_by_field_name("body")
        if not body or any(
            n.type in {"throw_statement", "return_statement", "continue_statement"}
            or (n.type == "identifier" and _text(n) in (cursor, stop, read["value"]))
            for n in _walk(body)
        ):
            return False
        i += 1
    if i >= len(steps) or _text(steps[i]) != f"{cursor} = {stop};":
        return False
    used = False
    for step in steps:
        for node in _walk(step):
            if (
                node.type == "assignment_expression"
                and _text(node.child_by_field_name("left")) == read["field"]
            ):
                return False
            if node.type == "identifier" and _text(node) == read["field"]:
                used = True
    return used


def _ranges(method: Node, value: str) -> Iterator[tuple[str, str, int]]:
    if any(
        n.type in ("class_body", "lambda_expression", "while_statement", "for_statement")
        or (
            n.type == "if_statement"
            and re.search(r"\b(?:false|true)\b", _text(n.child_by_field_name("condition")))
        )
        or (n.type == "assignment_expression" and _text(n.child_by_field_name("left")) == value)
        for n in _walk(method)
    ):
        return
    for block in _walk(method):
        if block.type != "block":
            continue
        steps = _statements(block)
        for i in range(len(steps) - 3):
            triple = steps[i : i + 3]
            if any(n.type != "local_variable_declaration" for n in triple):
                continue
            read = _RANGE.fullmatch(" ".join(map(_text, triple)))
            if (
                read
                and read["value"] == value
                and (words := _spelling(read["scan"]))
                and {"end", "non"}.intersection(words[:-1])
                and _advanced(read, steps[i + 3 :])
            ):
                yield words[-1], _root(read["field"]), int(read["width"])


def _consumed(
    cls: _Class, owner: _Declaration, name: str, result: str
) -> Iterator[tuple[str, str, int]]:
    entry = cls.methods.get(name)
    if not entry or not (arg := _static(entry, result)):
        return
    steps = _body(entry)
    if len(steps) >= 3 and (state := re.fullmatch(r"(\w+) (\w+) = new \1\(0\);", _text(steps[0]))):
        call = re.fullmatch(
            rf"{result} (\w+) = {owner.name}\.(\w+)\({arg[1]}, {state[2]}\);", _text(steps[1])
        )
        if not call or _text(steps[-1]) != f"return {call[1]};":
            return
        if any(
            n.type in ("return_statement", "assignment_expression", "update_expression")
            for step in steps[2:-1]
            for n in _walk(step)
        ):
            return
        entry = cls.methods.get(call[2])
        if not entry or not (arg := _static(entry, result, state[1])):
            return
    yield from _ranges(entry, arg[1])


def _sites(
    catalog: FileCatalog,
    sources: Mapping[str, str],
    parser: Parser,
    caller: _Declaration,
    target: _Declaration,
    digest: Callable[[str], bytes],
) -> Iterator[Fallback]:
    root = parser.parse(sources[caller.path].encode()).root_node
    cls = _class(catalog, root, caller)
    if not cls or target.name not in (imports := _imports(root, caller, catalog, sources)):
        return
    if (
        sum(
            n.type in {"identifier", "type_identifier"} and _text(n) == target.name
            for n in _walk(cls.node)
        )
        != 1
    ):
        return
    if parent := cls.node.child_by_field_name("superclass"):
        base = re.fullmatch(r"extends (\w+)(?:<\w+>)?", _text(parent))
        if not base or base[1] not in imports or not (row := _type(catalog, base[1])):
            return
        inherited = sources[row.path]
        if len(inherited.encode()) > _MAX_FILE or target.name in inherited or "\\u" in inherited:
            return
        direct = _class(catalog, parser.parse(inherited.encode()).root_node, row)
        if not direct or direct.node.child_by_field_name("superclass"):
            return
    other = parser.parse(sources[target.path].encode()).root_node
    helper = _class(catalog, other, target)
    if not helper or helper.node.child_by_field_name("superclass"):
        return
    for method in cls.methods.values():
        result = _text(method.child_by_field_name("type"))
        if (
            result not in cls.imports
            or cls.imports[result] != helper.imports.get(result)
            or not (via := _attempt(method, target.name))
        ):
            continue
        actor, attempts, operation = via
        for unit, field, width in _consumed(helper, target, operation, result):
            yield Fallback(
                (caller.path, target.path),
                target.name,
                frozenset(map(digest, _parts(actor))),
                frozenset(map(digest, _parts(attempts))),
                digest(result),
                digest(unit),
                digest(field),
                width,
            )


def java_fallbacks(
    catalog: FileCatalog, sources: Mapping[str, str], digest: Callable[[str], bytes]
) -> tuple[Fallback, ...]:
    candidates = {
        row.name: row
        for path, text in sources.items()
        if "Math.min(" in text
        and (row := _type(catalog, path.rsplit("/", 1)[-1][:-5]))
        and row.path == path
    }
    if not candidates or "Math" in catalog._owners or "String" in catalog._owners:
        return ()
    routes = [
        (path, candidates[m[1]])
        for path, text in sources.items()
        if "catch" in text
        for m in _FORWARD.finditer(text)
        if m[1] in candidates and candidates[m[1]].path != path
    ]
    if not routes or len(routes) > 8:
        return ()
    files = [sources[p] for path, target in routes for p in (path, target.path)]
    # Reserve a file for each possible superclass before parsing the first caller.
    inherited = sum(_MAX_FILE for path, _ in routes if "extends" in sources[path])
    if (
        any(len(text.encode()) > _MAX_FILE or "\\u" in text for text in files)
        or inherited + sum(len(text.encode()) for text in files) > _BUDGET
        or not (parser := _parser())
    ):
        return ()
    return tuple(
        site
        for path, target in routes
        if (owner := _type(catalog, path.rsplit("/", 1)[-1][:-5])) and owner.path == path
        for site in _sites(catalog, sources, parser, owner, target, digest)
    )
