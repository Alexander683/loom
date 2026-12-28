"""Separate a filename in the report from the operation a question asks for."""

from __future__ import annotations

import pytest
from loom.file_selection import shortlist, tool_files

from tests.unit.test_sdk_file_sources import _COMMIT, _catalog, _preview, _select

_REPORT = "The nightly invoice reconciliation fails. "
_ASK = "Where does the service reject duplicate orders?"


def _files(language: str) -> dict[str, str]:
    if language == "py":
        return {
            "src/invoice.py": "def nightly_invoice_reconciliation():\n    return render(nightly_invoice)\n",
            "src/guards.py": 'def reject(orders):\n    if len(set(orders)) != len(orders):\n        raise ValueError("duplicate orders")\n',
        }
    return {
        "src/invoice.ts": "function nightlyInvoiceReconciliation(){ return render(nightlyInvoice); }\n",
        "src/guards.ts": 'function reject(orders:string[]){if (new Set(orders).size !== orders.length) throw Error("duplicate orders")}\n',
    }


@pytest.mark.parametrize("language", ["py", "ts"])
@pytest.mark.parametrize(
    ("question", "competitor"),
    [
        (_ASK, "reject"),
        ("Which function rejects duplicate orders?", "reject"),
        ("Find the method that rejects duplicate orders.", "reject"),
        ("Show me the method that rejects duplicate orders.", "reject"),
        ("Point me to the function that rejects duplicate orders.", "reject"),
        ("Could you show me  the function that rejects duplicate orders?", "reject"),
        (_ASK, "_reject"),
        ("Which function logs duplicate orders?", "log"),
        ("Where does the service log duplicate orders?", "log"),
        ("Is there a function that rejects duplicate orders?", "reject"),
        ("Where is there a check to reject duplicate orders?", "reject"),
    ],
)
async def test_a_competing_filename_must_support_the_question_itself(
    language: str, question: str, competitor: str
) -> None:
    files = _files(language)
    guard = "src/guards." + language
    files[guard] = files[guard].replace("reject", competitor)
    catalog = _catalog(files)
    query = _REPORT + question
    eager = catalog.with_sources(files, expected_commit=_COMMIT)
    deferred = catalog.defer_sources(lambda *_: files, expected_commit=_COMMIT)
    assert eager and deferred
    for local in catalog, eager, deferred:
        assert not local.shortlist(query, expected_commit=_COMMIT)
    for paths in (tuple(files), tuple(reversed(files))):
        page = _preview(paths, sources=files)
        assert not shortlist(query, "code-a", page)
        assert tool_files(query, "code-a", page) == (None, ())
        assert not await _select(page, query, files)


@pytest.mark.parametrize("language", ["py", "ts"])
@pytest.mark.parametrize(
    "question",
    [
        "Where does the service reconcile the invoice?",
        "Where does the service run nightly reconciliation?",
        "Where does it render billing output?",
        "Where does the service render its output?",
        "Where does the service render that report?",
        "Where does the service render those reports?",
        "Which method renders this report?",
    ],
)
async def test_the_action_can_name_the_file_or_refer_to_the_report(
    language: str, question: str
) -> None:
    files = _files(language)
    files["src/guards." + language] = (
        "def render(label):\n    return str(label)\n"
        if language == "py"
        else "function render(label:string){ return label }\n"
    )
    catalog = _catalog(files)
    page = _preview(tuple(files), sources=files)
    query = _REPORT + question
    expected = (next(iter(files)),)
    assert catalog.shortlist(query, expected_commit=_COMMIT) == expected
    assert shortlist(query, "code-a", page) == expected
    assert await _select(page, query, files) == expected


@pytest.mark.parametrize("language", ["py", "ts"])
@pytest.mark.parametrize(
    "replacement", ["count", "reject_monthly_batch", "order", "service", "duplicate"]
)
def test_an_unrelated_declaration_is_not_a_competing_action(
    language: str, replacement: str
) -> None:
    files = _files(language)
    path = "src/guards." + language
    if language == "ts":
        replacement = "rejectMonthlyBatch" if replacement.startswith("reject") else replacement
    files[path] = (
        f"def {replacement}(batch):\n    return len(batch)\n"
        if language == "py"
        else f"function {replacement}(batch:string[]){{return batch.length}}\n"
    )
    # This module also handles duplicate orders. Its name alone only describes the report.
    invoice = "src/invoice." + language
    if language == "py":
        files[invoice] = (
            "def nightly_invoice_reconciliation():\n    return reconcile(reject_duplicates=True)\n"
        )
    else:
        files[invoice] = (
            "function nightlyInvoiceReconciliation(){ return reconcile({rejectDuplicates:true}); }\n"
        )
    query = _REPORT + _ASK
    catalog = _catalog(files)
    assert catalog.shortlist(query, expected_commit=_COMMIT) == (invoice,)
    assert shortlist(query, "code-a", _preview(tuple(files), sources=files)) == (invoice,)


@pytest.mark.parametrize("language", ["py", "ts"])
async def test_a_shared_actor_cannot_supply_the_missing_action(language: str) -> None:
    files = _files(language)
    name = "src/invoice." + language
    files[name] = (
        files[name]
        .replace("nightly_invoice_reconciliation", "invoice_service")
        .replace("nightlyInvoiceReconciliation", "invoiceService")
    )
    page = _preview(tuple(files), sources=files)
    query = _REPORT + _ASK
    assert not _catalog(files).shortlist(query, expected_commit=_COMMIT)
    assert not shortlist(query, "code-a", page)
    assert not await _select(page, query, files)
