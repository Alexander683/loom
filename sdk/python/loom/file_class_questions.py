"""Find the requested Python class when another class describes the observation."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

from loom.file_intent import class_subject, sentences, simple_report
from loom.file_scoped_pairs import OTHER_CLASS_TARGET, directories_agree, indexed_class
from loom.file_selection import (
    _EXCLUSION,
    _OTHER_INTENT,
    _OTHER_OWNER,
    _locations,
    _ordered_anchors,
    class_report,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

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
    r"\b(?:and|or|if|whose|after|while|during|since|first|then|including|besides|"
    r"only|additional|except|by|instead|using|show|explain|find|point|callers?)\b",
    re.I,
)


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
        asked = set(terms(rest))
        if not asked:
            return False
        if first in {"decide", "decides", "choose", "chooses"}:
            # A decision can name a mode controlled by a field in the condition.
            marker = re.search(r" in ([a-z]+) (?:mode|state)\b", rest)
            predicate = set(terms(marker[1])) if marker else asked - set(terms(self.owner.name))
            return (
                any(predicate.intersection(c) for m in members for c in m.conditions)
                and len({w for m in members for w in asked.intersection(m.identifiers)}) >= 2
            )
        observed = set(terms(self.report))
        refers = re.fullmatch(r"(?:this|that|these|those) ([a-z]+)", rest)
        for method in members:
            identifiers = method.identifiers
            if verb in identifiers and asked & identifiers:
                # Do not swap the verb with its object in a compound method name.
                if verb not in method.operation or verb in method.verbs:
                    return True
            if refers and len(observed & identifiers) >= 2:
                if asked & identifiers & observed:
                    return True
                if (
                    first in {"make", "makes", "draw", "draws"}
                    and refers[1] in {"choice", "distinction", "decision"}
                    and any(c & observed for c in method.conditions)
                ):
                    return True
        return False


def _observation(report: str, name: str) -> bool:
    # A test can supply the input. A request to locate the test needs another file.
    if class_report(report):
        return True
    text = re.sub(rf"\b{re.escape(name)}\b", "Component", report)
    if re.match(r"^In (?:an?|the|my|our) Component test, (?=[a-z]+ing )", text):
        text = "The " + text.split(", ", 1)[1]
        text = re.sub(r",? but (?=[a-z]+ing )", " but the ", text)
    elif re.search(r" in (?:my|our|the|an?) Component test$", text):
        text = text.rsplit(" in ", 1)[0].replace(", but ", " but ")
    elif not re.match(
        r"^(?:I|We) (?:registered|created|configured|installed|used|added|selected|loaded) "
        r"(?:an?|the|my|our) (?:[a-z]+ )?Component(?: |$)",
        text,
    ):
        return False
    return bool(
        not _OTHER_INTENT.search(text)
        and not re.search(
            r"\b(?:not|nor|never|neither|cannot|or|either|then|plus|alongside|"
            r"asked|please|requires?|answer|add|expect|expecting|expected)\b|n't\b",
            text,
            re.I,
        )
        and simple_report(text)
        and re.match(r"(?:(?:The|My|Our|An?) [a-zA-Z]+ |(?:I|We) [a-z]+ed )", text)
    )


def request(catalog: FileCatalog, query: str) -> Question | None:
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
            r"\b(?:on|for|in(?! [a-z]+ (?:mode|state)\b)|at(?! its default$))\b", role.action, re.I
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
