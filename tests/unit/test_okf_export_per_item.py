"""`loom export` and rows that carry per-item items: the summary line counts the rows the
listing left out for them, once, only when the server counts them, and the bundle counts
none; `loom import` reads its target as any client does, so a run finds the rows it wrote
there, a kept one included."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest

from server.cli import okf as cli_okf
from server.core.per_item_scope import FIELD
from tests.unit.cli_notes import okf_client_over
from tests.unit.test_okf_cli_sync import _TOKEN, _bundle, _entry, _FakeLoom

_LEFT = "rows left out as restricted (drew on items only some readers may open)"
# No count: the server answers no `include_per_item` entry.
_UNCOUNTED = object()


class _Counting:
    """`_FakeLoom` behind a server whose listings count the rows they left out: each
    memory.list page and memory.keys answer carries `left_out` in its `include_per_item`
    entry (`_UNCOUNTED`: no entry). Each request is kept as the client sent it."""

    def __init__(self, loom: _FakeLoom, left_out: object) -> None:
        self.loom, self.left_out = loom, left_out
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def post(self, op: str, body: dict[str, Any]) -> dict[str, Any]:
        self.requests.append((op, body))
        answer = await self.loom.post(op, body)
        if op not in ("memory.list", "memory.keys") or self.left_out is _UNCOUNTED:
            return answer
        entry = {
            "field": FIELD,
            "requested": body.get(FIELD),
            "served": {"items": "none", "rows": "none"},
            "reason": "left_out",
            "left_out": self.left_out,
        }
        return {**answer, "applied": [entry]}


def _two_rows() -> _FakeLoom:
    loom = _FakeLoom()
    loom.put("writer-a", "a", value="The queue drains nightly.", status="active")
    loom.put("writer-a", "b", value="The index rebuilds weekly.", status="active")
    return loom


def _export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, server: _Counting) -> int:
    okf_client_over(monkeypatch, server, {})
    monkeypatch.setattr(cli_okf, "_server_build", lambda _url: "")
    parser = argparse.ArgumentParser()
    cli_okf.register_okf_cli(parser.add_subparsers())
    args = parser.parse_args(
        ["export", "--server-url", "http://loom", "--token", "t", "--org", "acme"]
        + ["--namespace", "dst", "--out", str(tmp_path / "b"), "--no-links"]
    )
    return int(args.func(args))


def test_the_summary_counts_the_rows_left_out_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fails when the summary line adds the count of each listing answer (two pages and
    the keys read each count the namespace's two rows), or when a file of the bundle
    names the count: the bundle reaches readers no item's list was checked for."""
    monkeypatch.setattr(cli_okf, "_PAGE", 1)  # one row a page: two pages
    server = _Counting(_two_rows(), 2)
    assert _export(tmp_path, monkeypatch, server) == 0
    summary = capsys.readouterr().out.splitlines()[0]
    assert summary.startswith("wrote 2 concepts") and summary.endswith(f", 2 {_LEFT}")
    assert [op for op, _ in server.requests].count("memory.list") == 2
    assert not any("restricted" in p.read_text() for p in (tmp_path / "b").rglob("*.md"))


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


def test_an_import_reads_its_target_as_any_client_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when an import's reads of its target send `include_per_item`: a run must find
    the rows it wrote there, a kept one among them, or it would write each again."""
    root = _bundle(tmp_path / "b", [_entry("a"), _entry("b")])
    server = _Counting(_FakeLoom(), _UNCOUNTED)
    okf_client_over(monkeypatch, server, {})
    parser = argparse.ArgumentParser()
    cli_okf.register_okf_cli(parser.add_subparsers())
    args = parser.parse_args(
        ["import", str(root), "--server-url", "http://loom", "--token", _TOKEN, "--org", "acme"]
        + ["--namespace", "dst", "--agent", "okf-sync", "--prune"]
    )
    assert int(args.func(args)) == 0
    reads = [body for op, body in server.requests if op.startswith(("memory.list", "memory.bulk"))]
    assert reads and not any(FIELD in body for body in reads)
