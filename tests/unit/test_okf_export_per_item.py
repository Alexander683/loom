"""`loom export` and rows that carry per-item items: the summary line takes the count of the
rows left out for them from the memory.keys answer, the one read of the whole namespace,
prints none when that read did not run or answered no count, and the bundle counts none;
`loom import` reads its target with the server's default for a bulk read."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest

from server.cli import okf as cli_okf
from server.core.per_item_scope import FIELD, CensusClass
from server.operations.content import CENSUS
from tests.unit.cli_notes import okf_client_over
from tests.unit.test_okf_cli_sync import _TOKEN, _bundle, _entry, _FakeLoom

_LEFT = "rows left out as restricted (drew on items only some readers may open)"
# No count: the server answers no `include_per_item` entry.
_UNCOUNTED = object()
# What each memory.list page counts: the rows its own leg left out, never the namespace's.
_PAGE_LEFT_OUT = 3
_BULK_READS = frozenset(op for op, cls in CENSUS.items() if cls is CensusClass.BULK)


def _applied(body: dict[str, Any], left_out: object) -> dict[str, Any]:
    """The `applied` of an answer to `body` whose read counted `left_out`."""
    return {
        "applied": [
            {
                "field": FIELD,
                "requested": body.get(FIELD),
                "served": {"items": "none", "rows": "none"},
                "reason": "left_out",
                "left_out": left_out,
            }
        ]
    }


class _Counting:
    """`_FakeLoom` behind a server that counts the rows its reads left out: memory.keys
    answers `left_out` in its `include_per_item` entry (`_UNCOUNTED`: no entry), and each
    memory.list page `_PAGE_LEFT_OUT`. Each request is kept as the client sent it."""

    def __init__(self, loom: _FakeLoom, left_out: object) -> None:
        self.loom, self.left_out = loom, left_out
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def post(self, op: str, body: dict[str, Any]) -> dict[str, Any]:
        self.requests.append((op, body))
        answer = await self.loom.post(op, body)
        if op == "memory.list":
            return {**answer, **_applied(body, _PAGE_LEFT_OUT)}
        if op == "memory.keys" and self.left_out is not _UNCOUNTED:
            return {**answer, **_applied(body, self.left_out)}
        return answer


def _two_rows() -> _FakeLoom:
    loom = _FakeLoom()
    loom.put("writer-a", "a", value="The queue drains nightly.", status="active")
    loom.put("writer-a", "b", value="The index rebuilds weekly.", status="active")
    return loom


def _export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: _Counting, *flags: str) -> int:
    okf_client_over(monkeypatch, server, {})
    monkeypatch.setattr(cli_okf, "_server_build", lambda _url: "")
    parser = argparse.ArgumentParser()
    cli_okf.register_okf_cli(parser.add_subparsers())
    args = parser.parse_args(
        ["export", "--server-url", "http://loom", "--token", "t", "--org", "acme"]
        + ["--namespace", "dst", "--out", str(tmp_path / "b"), "--no-links", *flags]
    )
    return int(args.func(args))


def test_the_summary_takes_the_count_memory_keys_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the summary line takes a memory.list page's count, or a sum or the
    largest of them, in place of the memory.keys answer's: a page counts the rows its own
    leg left out. Fails too when a file of the bundle names the count: the server counts
    only rows every item's list admits to the caller, and a bundle reaches readers no
    list was checked for."""
    monkeypatch.setattr(cli_okf, "_PAGE", 1)  # one row a page: two pages
    server = _Counting(_two_rows(), 2)
    assert _export(tmp_path, monkeypatch, server) == 0
    summary = capsys.readouterr().out.splitlines()[0]
    assert summary.startswith("wrote 2 concepts") and summary.endswith(f", 2 {_LEFT}")
    assert [op for op, _ in server.requests].count("memory.list") == 2
    assert not any("restricted" in p.read_text() for p in (tmp_path / "b").rglob("*.md"))


@pytest.mark.parametrize("flags", [("--limit", "1"), ("--include-tombstoned",)])
def test_no_count_is_printed_when_memory_keys_did_not_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flags: tuple[str, ...],
) -> None:
    """Fails when an export that does not read memory.keys (one stopped at `--limit`, or
    one that keeps deleted rows) prints a count from its memory.list pages, which would
    read as the namespace's."""
    server = _Counting(_two_rows(), 2)
    assert _export(tmp_path, monkeypatch, server, *flags) == 0
    assert "memory.keys" not in {op for op, _ in server.requests}
    assert "restricted" not in capsys.readouterr().out


@pytest.mark.parametrize("left_out", [_UNCOUNTED, None, 0])
def test_no_count_is_printed_without_one_the_server_answered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    left_out: object,
) -> None:
    """Fails when the summary line names restricted rows for a server that counts none
    (a release that does not count), one whose count failed (a partial count would read
    as exact) or one that counted none."""
    assert _export(tmp_path, monkeypatch, _Counting(_two_rows(), left_out)) == 0
    assert "restricted" not in capsys.readouterr().out


def test_an_import_reads_its_target_with_the_servers_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when an import's bulk reads of its target send `include_per_item`: the
    export's field keeps per-item rows out of a bundle, and an import's reads decide what
    it writes, prunes and retracts in its target and reach no bundle. The bundle marks
    its links complete, so the import reads the target's links and, to prune, the
    caller's own."""
    edge = {"from_key": "a", "to_key": "b", "relation": "supports", "author": "x"}
    root = _bundle(tmp_path / "b", [_entry("a"), _entry("b")], edges=[edge])
    server = _Counting(_FakeLoom(), _UNCOUNTED)
    okf_client_over(monkeypatch, server, {})
    parser = argparse.ArgumentParser()
    cli_okf.register_okf_cli(parser.add_subparsers())
    args = parser.parse_args(
        ["import", str(root), "--server-url", "http://loom", "--token", _TOKEN, "--org", "acme"]
        + ["--namespace", "dst", "--agent", "okf-sync", "--prune"]
    )
    assert int(args.func(args)) == 0
    reads = [(op, body) for op, body in server.requests if op in _BULK_READS]
    assert {op for op, _ in reads} == {"memory.list", "memory.bulk_get", "memory.export_evidence"}
    edge_reads = [body for op, body in reads if op == "memory.export_evidence"]
    assert {bool(body.get("own")) for body in edge_reads} == {False, True}
    assert not any(FIELD in body for _, body in reads)
