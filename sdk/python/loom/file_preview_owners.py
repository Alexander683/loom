"""Check explicitly requested classes against live method previews."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from loom.file_intent import ClassRole, class_role, class_roles, sentences, simple_report
from loom.file_scoped_pairs import (
    OTHER_CLASS_TARGET,
    directories_agree,
    indexed_class,
    indexed_method,
    unscoped_report,
)
from loom.file_selection import (
    _EXCLUSION,
    _OTHER_INTENT,
    _OTHER_OWNER,
    _locations,
    _ordered_anchors,
    _python_body,
    _python_method_owner,
    _python_names,
    _python_stub,
)

if TYPE_CHECKING:
    from loom.file_catalog import FileCatalog, _Declaration
    from loom.file_scoped_pairs import Method

_Terms = Callable[[str], Iterator[bytes]]
_Leads = Callable[[str, str], bool]


class _Member(NamedTuple):
    method: _Declaration
    action: str
    details: frozenset[bytes]
    direct: bool
    exact: bool

    def supported(self, methods: tuple[Method, ...], leads: _Leads | None) -> bool:
        if self.exact:
            return True
        if not leads:
            return False
        for site in methods:
            if site.declaration is not self.method:
                continue
            # An explicit action needs all its objects. For a description,
            # require independent evidence in the method name and body.
            if self.direct:
                if not self.details <= site.identifiers:
                    return False
            elif self.details.isdisjoint(site.identifiers):
                return False
            return leads(self.method.path, self.action)
        return False


class Members(NamedTuple):
    matches: tuple[_Member, ...]

    def paths(
        self, methods: tuple[Method, ...] = (), leads: _Leads | None = None
    ) -> tuple[str, ...]:
        if not all(m.supported(methods, leads) for m in self.matches):
            return ()
        return tuple(m.method.path for m in self.matches)


def _preview_method(
    catalog: FileCatalog, rows: Mapping[str, Mapping[str, Any]], name: str
) -> tuple[_Declaration, bool, list[ast.stmt] | None] | None:
    cls = indexed_class(catalog, name)
    if not cls or not (row := rows.get(cls.path)) or row.get("via") != "both":
        return None
    names = _python_names(row)
    if not names or names[0] != name or row.get("kind") not in ("function", "method"):
        return None
    method = indexed_method(cls, names[1], catalog._owners.get(names[1], ()))
    if (
        not method
        or method.qualified != row["symbol"]
        or method.start != row["start_line"]
        or method.end != row["end_line"]
    ):
        return None
    numbered = row["body"].removesuffix("\n").split("\n")
    lines = [line.partition("\t")[2] for line in numbered]
    if numbered[0].partition("\t")[0] != str(method.start) or lines[0].lstrip().startswith("@"):
        return None
    complete = len(lines) == method.end - method.start + 1
    body = _python_body(lines)
    if body is None:
        if complete:
            return None
    elif _python_stub(body, complete=complete):
        return None
    return method, complete, body


def _match(
    catalog: FileCatalog, rows: Mapping[str, Mapping[str, Any]], role: ClassRole, terms: _Terms
) -> _Member | None:
    name, action = role
    if OTHER_CLASS_TARGET.search(action) or _ordered_anchors(action):
        return None
    if any(word in catalog._owners for word in re.findall(r"\b[A-Z]\w*\b", action)):
        return None
    checked = _preview_method(catalog, rows, name)
    if not checked:
        return None
    method, complete, body = checked
    # Use the full action vocabulary. Dropping "get" from get_stored_receipt
    # would turn a read into an exact match for "store the receipt".
    ordered = tuple(terms(re.sub(r"\b(?:an?|the) ", "", action)))
    label = tuple(terms(method.name))
    words = frozenset(ordered)
    if len(words) < 2 or words.isdisjoint(label):
        return None
    details = words.difference(label)
    exact = complete and ordered == label
    direct = ordered[0] == label[0]
    if not exact:
        if (not details and ordered != label) or (
            not direct and (len(label) < 2 or ordered[0] in label)
        ):
            return None
        # A partial preview match needs a method with a branch.
        if complete and not any(
            isinstance(node, ast.If)
            for statement in body or ()
            if not isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            for node in ast.walk(statement)
        ):
            return None
    return _Member(method, action, details, direct, exact)


def method_roles(query: str, preview: Mapping[str, Any]) -> tuple[ClassRole, ...] | None:
    """A file-level match cannot override a conflict in a requested method."""
    roles: tuple[ClassRole, ...] | None = class_roles(query)
    if not roles:
        parts = sentences(query)
        if (
            len(parts) != 2
            or parts[0].asked
            or len(_ordered_anchors(query)) < 2
            or not unscoped_report(parts[0].text)
            or not (role := class_role(parts[1].action))
            or _ordered_anchors(role.action)
        ):
            return None
        roles = (role,)
    owners = {_python_method_owner(row) for row in preview["results"]}
    return roles if all(role.name in owners for role in roles) else None


def requested_members(
    catalog: FileCatalog,
    query: str,
    roles: tuple[ClassRole, ...],
    files: Mapping[str, str],
    preview: Mapping[str, Any],
    terms: _Terms,
) -> Members | None:
    if _OTHER_INTENT.search(query) or _OTHER_OWNER.search(query) or _EXCLUSION.search(query):
        return None
    if files.keys() - {m.path for m in catalog._modules}:
        return None
    rows = {r["path"]: r for r in preview["results"] if r["path"] in files}
    matches = []
    for role in roles:
        member = _match(catalog, rows, role, terms)
        if not member or (
            len(roles) == 1
            and (
                not member.exact
                or not directories_agree(catalog, sentences(query)[0].text, member.method.path)
            )
        ):
            return None
        matches.append(member)
    matches.sort(key=lambda m: tuple(files).index(m.method.path))
    if not _locations(query, tuple(m.method.path for m in matches)):
        return None
    return Members(tuple(matches))


# A sentence about what happened may contain a second class name or a
# description of a collection. It cannot request an additional location.
_SCOPE = re.compile(
    r"\b(?:sources?|targets?|implementations?|locations?|paths?|files?|modules?|"
    r"packages?|directories|directory|repos?|repositories|repository|branch(?:es)?|"
    r"checkout|version|commit|revision|fork|tag|must|should|needed|wanted|needs|"
    r"require[ds]?|requested|please|include[ds]?|shown|listed|both|separate|elsewhere|"
    r"other|different|instead|under|outside|inside|within|via|against|only|except|"
    r"tagged|from|on|using|as of|at|near|besides|else|namespaces?|folders?|first|second)\b",
    re.I,
)


def _observation(text: str) -> bool:
    if not re.match(
        r"(?:I|We) (?:[a-z]+ed|got|saw|gave|sent|ran|tried|found|made|had|set|put) ", text
    ):
        return False
    # An article distinguishes the noun from an instruction to list names.
    report = re.sub(r"\ba list of (?:file (?=names?\b))?", "a collection of ", text)
    if report.startswith(("I ", "We ")):
        report = re.sub(r" and (?=got |saw |noticed |observed |received )", " and I ", report)
    return bool(
        simple_report(report)
        and not _SCOPE.search(report)
        and not re.search(
            r"\b(?:nor|except|rather|instead|also|not|never|avoid|plus|including|or)\b",
            report,
            re.I,
        )
    )


class _Observation(NamedTuple):
    method: _Declaration
    action: frozenset[bytes]
    context: frozenset[bytes]
    verbs: frozenset[bytes]

    def supported(self, site: Method) -> bool:
        if site.declaration is not self.method:
            return False
        # The report must describe a condition and the question must add
        # a detail from the body. A class name alone supports neither.
        observed = self.context & site.body
        objects = self.action & site.body
        if (
            not objects
            or objects != self.action
            or not any(observed & test for test in site.conditions)
        ):
            return False
        if self.verbs:
            return bool(site.verbs & self.verbs and objects & observed and observed - objects)
        return len(observed) >= 2 and any(
            objects - test and (observed - objects) & test for test in site.conditions
        )


class Observations(NamedTuple):
    checks: tuple[_Observation, ...]

    def paths(self, methods: tuple[Method, ...]) -> tuple[str, ...]:
        if not all(any(check.supported(site) for site in methods) for check in self.checks):
            return ()
        return tuple(check.method.path for check in self.checks)


def _check_action(
    method: _Declaration, action: str, context: frozenset[bytes], terms: _Terms
) -> _Observation | None:
    verb, _, details = action.partition(" ")
    # A decision can name an outcome, or the value of a specific field.
    # Keep the object separate from the decision verb and generic "value".
    if verb in ("decide", "choose", "determine"):
        if details.startswith("to "):
            prefix = re.match(r"to (?:use|choose|select|set|enable|apply) (?:for )?", details)
            if not prefix:
                return None
            details = details[prefix.end() :]
        details = re.sub(r"^(?:the |an? )?(?:missing |special |default )?", "", details)
        details = details.removesuffix(" value")
        obj = frozenset(terms(details))
        if not obj:
            return None
        # A report may qualify the outcome. Its noun must occur in code.
        noun = frozenset(terms(details.split()[-1]))
        if not noun or not obj - noun <= context:
            return None
        return _Observation(method, noun, context, frozenset())
    # A demonstrative refers to objects already described in the report.
    direct = re.fullmatch(r"(?:these|those|that) ([a-z]+)(?: to its [a-z]+)?", details)
    if not direct:
        return None
    objects = frozenset(terms(direct[1]))
    verbs = frozenset(terms("add append" if verb == "add" else verb))
    if verbs and objects and objects <= context:
        return _Observation(method, objects, context, verbs)
    return None


def observed_methods(
    catalog: FileCatalog,
    query: str,
    files: Mapping[str, str],
    preview: Mapping[str, Any],
    terms: _Terms,
) -> Observations | None:
    parts = sentences(query)
    if (
        len(parts) != 2
        or parts[0].asked
        or not parts[1].asked
        or "  " in query
        or not _observation(parts[0].text)
        or _OTHER_INTENT.search(query)
        or _OTHER_OWNER.search(query)
        or _EXCLUSION.search(query)
        or files.keys() - {m.path for m in catalog._modules}
    ):
        return None
    report = parts[0].text
    # A subordinate infinitive is the object of "decide", not a new request.
    ask = parts[1].text.replace(" decide what to ", " decide to ")
    if (
        not ask.lower().startswith("where does ")
        or _SCOPE.search(ask)
        or OTHER_CLASS_TARGET.search(ask)
        or re.search(
            r"\b(?:in|using|if|when|before|after|during|by|with|whose|for both)\b", ask, re.I
        )
    ):
        return None
    roles: tuple[ClassRole, ...] | None = class_roles(ask)
    if not roles:
        if not (role := class_role(ask)):
            return None
        roles = (role,)
    names = {role.name for role in roles}
    mentioned = {w for w in parts[0].words if w[:1].isupper() and w in catalog._owners}
    if (
        len(names) != len(roles)
        or len(names | mentioned) != 2
        or any(not indexed_class(catalog, n) for n in mentioned)
        or set(_ordered_anchors(report)) - names - mentioned
    ):
        return None
    rows = {r["path"]: r for r in preview["results"] if r["path"] in files}
    checks = []
    for role in roles:
        if not re.fullmatch("[a-z]+(?: [a-z]+)+", role.action):
            return None
        checked = _preview_method(catalog, rows, role.name)
        if not checked:
            return None
        observed = _check_action(checked[0], role.action, frozenset(terms(report)), terms)
        if not observed:
            return None
        checks.append(observed)
    checks.sort(key=lambda m: tuple(files).index(m.method.path))
    paths = tuple(m.method.path for m in checks)
    if (
        len(set(paths)) != len(paths)
        or not _locations(query, paths)
        or not directories_agree(catalog, query, *paths)
    ):
        return None
    return Observations(tuple(checks))
