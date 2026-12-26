"""`loom export` of a namespace that holds rows carrying per-item items, and
`loom import --prune` of its bundle, in this process over HTTP (`per_item_writes`): `eng`
holds bot w's two notes labelled with the copy `P`, whose list names x and l, and a row
every reader of `eng` reads; x signs in from the CLI, reads `P` and writes into `eng`.

Under any flag the bundle holds none of the labelled notes, x's row kept because it drew on
`P` and x's labelled revision of a key, though x's own login wrote the last two, and is
still marked complete; its output names no item. A reader the list leaves out exports the
same bundle and its summary counts nothing. `loom import --prune` of the bundle into another
namespace writes none of those rows and withdraws the copy of a key an earlier export
carried before its current version was labelled. That each read of the export sends
`include_per_item: false` is checked as sent by `tests/unit/test_publication_commands.py`.

The CLI runs in a thread on its own event loop, and each request it sends is answered by
the server on the test's loop (`_cli_in_process.served_by`).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
from pathlib import Path
from typing import Any

import httpx
import pytest

from server.cli import okf as cli_okf
from server.memory.domain import okf_lint
from tests.integration._cli_in_process import served_by
from tests.integration.per_item_world import ROWS
from tests.integration.per_item_writes import (  # noqa: F401 — fixture reuse
    AGENT,
    ENG,
    SHADOW,
    Writes,
    kept_entries,
    labelled_reads,
    per_item,
    served,
    writes,
)

pytestmark = pytest.mark.asyncio

COPY = "eng-copy"
PLAIN = {"office": "The office opens at eight."}
# Bot w's notes, labelled with `P` (`per_item_world.ROWS`).
LABELLED = ("pricing", "roadmap")


async def _loom(w: Any, monkeypatch: pytest.MonkeyPatch, token: str, *argv: str) -> tuple[int, str]:
    """`loom <argv>` against the server in this process with `token`: its exit code and
    standard output."""
    loop = asyncio.get_running_loop()
    answer = served_by(w.http)

    def handle(request: httpx.Request) -> httpx.Response:
        return asyncio.run_coroutine_threadsafe(answer(request), loop).result(timeout=300)

    real = cli_okf._Client

    def client(args: argparse.Namespace, tok: str) -> Any:
        made = real(args, tok)
        made._c = httpx.AsyncClient(
            base_url=args.server_url,
            transport=httpx.MockTransport(handle),
            headers=made._c.headers,
            timeout=300.0,
        )
        return made

    monkeypatch.setattr(cli_okf, "_Client", client)
    monkeypatch.setattr(cli_okf, "_server_build", lambda _url: "")
    parser = argparse.ArgumentParser()
    cli_okf.register_okf_cli(parser.add_subparsers())
    args = parser.parse_args(
        [*argv, "--server-url", "http://test", "--token", token, "--org", w.org]
    )
    printed: list[str] = []

    def run() -> int:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = int(args.func(args))
        printed.append(out.getvalue())
        return rc

    rc = await asyncio.to_thread(run)
    return rc, printed[0]


async def _export(
    world: Writes, monkeypatch: pytest.MonkeyPatch, who: str, out: Path, *flags: str
) -> tuple[dict[str, str], str]:
    """`who`'s export of `eng` into `out`: the bundle's files and the command's output."""
    rc, printed = await _loom(
        world.w, monkeypatch, world.w.tokens[who], "export", "--namespace", ENG,
        "--out", str(out), *flags,
    )  # fmt: skip
    assert rc == 0, printed
    return okf_lint.read_bundle(out), printed


def _keys(files: dict[str, str]) -> set[str]:
    return {c.memory_key for c in cli_okf._walk_bundle(files)}


async def _plain_row(world: Writes) -> None:
    """The row every reader of `eng` reads: bot w's write outside its run, which read
    nothing but the target."""
    for key, text in PLAIN.items():
        body = {"namespace": ENG, "agent": AGENT, "memory_key": key, "value": text, "labels": []}
        assert (await world.w.ok("w", "memory.set", body))["input_namespaces"] == []


async def _live_keys(world: Writes, who: str, namespace: str, **more: Any) -> set[str]:
    body = {"namespace": namespace, "agent": "*", "user_id": "*", "session_id": "*"}
    listed = await world.w.ok(who, "memory.list", {**body, "limit": 100, **more})
    return {str(e["memory_key"]) for e in listed["entries"]}


async def test_the_export_carries_no_row_that_drew_on_an_item(
    writes: Writes,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    mint_test_token: Any,
    tmp_path: Path,
) -> None:
    w = writes.w
    await _plain_row(writes)
    # x's row of `budget`, written before x read any item: every reader of `eng` reads it.
    await writes.ok("budget", "The budget review is in May.")
    first, _ = await _export(writes, monkeypatch, "xw", tmp_path / "first")
    assert _keys(first) == {"budget", *PLAIN}
    w.tokens["importer"] = mint_test_token(
        org=w.org, namespaces=[COPY], roles=["writer"], subject="sa:okf-sync"
    )
    target = ("--namespace", COPY, "--agent", "okf-sync", "--prune")
    rc, printed = await _loom(
        w, monkeypatch, w.tokens["importer"], "import", str(tmp_path / "first"), *target
    )
    assert rc == 0, printed
    assert await _live_keys(writes, "admin", COPY) == {"budget", *PLAIN}

    # x reads `P`: x's labelled revision of `budget` moves its current version into the
    # shadow, and x's next row is kept for x.
    await writes.read(w.item_p)
    await writes.ok("budget", "The budget review moves to June.", per_item_outcome="labelled")
    await writes.ok("launch", "The launch waits for the pricing sign-off.")
    (kept,) = await writes.heads("launch")
    assert (kept["namespace"], kept_entries(kept["entries"])) == (SHADOW, ["user:x#kept"])
    assert {h["namespace"] for h in await writes.heads("budget")} == {SHADOW}

    drawn = {"budget", "launch", *LABELLED}
    for flags in ((), ("--no-evidence",), ("--include-high",)):
        out = tmp_path / ("bundle" + "".join(flags))
        files, printed = await _export(writes, monkeypatch, "xw", out, *flags)
        assert _keys(files) == set(PLAIN), flags
        assert okf_lint.generation_pointer(files)["complete"] is True, flags
        text = "\n".join(files.values())
        left = ("pricing sign-off", "moves to June", *ROWS.values())
        assert not any(t in text for t in left), flags
        assert w.item_p.source_uri not in printed and w.item_p.mirror not in printed
    # The reads the export makes serve none of them, though x's own login wrote two.
    assert not drawn & await _live_keys(writes, "xw", ENG, include_per_item=False)

    # r reads `eng` and `P`'s list leaves r out: the same bundle, and nothing counted.
    files, printed = await _export(writes, monkeypatch, "r", tmp_path / "r")
    assert _keys(files) == set(PLAIN) and "restricted" not in printed

    # The import of x's bundle writes none of them and withdraws the copy of `budget`.
    rc, printed = await _loom(
        w, monkeypatch, w.tokens["importer"], "import", str(tmp_path / "bundle"), *target
    )
    assert rc == 0, printed
    assert await _live_keys(writes, "admin", COPY) == set(PLAIN)
