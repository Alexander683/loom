"""Every first-party client names its build in `X-Loom-SDK: <client>/<version>`, which the
server reads to serve it the defaults of the release it was built for
(`server/core/client_build.py`).

Each directory a client ships from either sends the header from a source named here, as
a client of `client_build.PER_ITEM_RELEASE`, or reaches the server through such a client,
or names no build and is served as an earlier release's client, which a reason says. A
new directory classified nowhere, a source that stops sending the header, a client the
map does not name and a version in a header that differs from its package's each fail.
Each client's own tests check the header as it is sent."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from server.core.client_build import PER_ITEM_RELEASE

ROOT = Path(__file__).resolve().parents[2]
_PLUGIN = ("lib/loom-client.mjs", "lib/server-version.mjs")
# Each client that names its build: the directory it ships from, and the files there that
# send the header and name the client in it.
NAMED: dict[str, tuple[str, tuple[str, ...]]] = {
    "loom-claude-code-plugin": ("integrations/claude-code-plugin", _PLUGIN),
    "loom-code-hook": ("integrations/code-hook", _PLUGIN),
    "loom-codex-plugin": ("integrations/codex-plugin", _PLUGIN),
    "loom-dashboard": ("frontend", ("src/api.ts",)),
    "loom-dotnet": ("sdk/dotnet", ("src/ClickHouse.Loom/LoomClient.cs",)),
    "loom-go": ("sdk/go", ("client.go",)),
    "loom-hermes": ("integrations/hermes-memory", ("client.py",)),
    "loom-java": ("sdk/java", ("src/main/java/com/clickhouse/loom/LoomClient.java",)),
    "loom-n8n": ("integrations/n8n", ("nodes/client.ts",)),
    "loom-py": ("sdk/python", ("loom/transport.py",)),
    "loom-ruby": ("sdk/ruby", ("lib/clickhouse/loom/client.rb",)),
    "loom-rust": ("sdk/rust", ("src/client.rs",)),
    "loom-ts": ("sdk/typescript", ("src/transport.ts", "src/version.ts")),
}
# The other directories clients ship from, and how their requests reach the server.
OTHERS: dict[str, str] = {
    "integrations/ax": "through the Python SDK",
    "integrations/cline": "through the Claude Code plugin's hooks",
    "integrations/cursor": "through the `loom` CLI's transcript ingest, which reads nothing",
    "integrations/dify": "through the Python SDK",
    "integrations/generic": "through the `loom` CLI's transcript ingest, which reads nothing",
    "integrations/grep-shim": (
        "no build: its one read, `code.enclosing`, is served as an earlier client's, so it "
        "is served no other principal's labelled row"
    ),
    "integrations/instructions-ci": "through the Claude Code plugin's `loom-instructions`",
    "integrations/langflow": "through the Python SDK",
    "integrations/okf-ci": "through the `loom` CLI's offline lint, which sends nothing",
}
# Where a client that writes its version into the header names its package's version.
PACKAGE_VERSIONS: dict[str, tuple[str, str]] = {
    "loom-dotnet": ("sdk/dotnet/src/ClickHouse.Loom/ClickHouse.Loom.csproj", r"<Version>([^<]+)<"),
    "loom-hermes": ("integrations/hermes-memory/plugin.yaml", r'^version: "([^"]+)"$'),
    "loom-java": ("sdk/java/pom.xml", r"^  <version>([^<-]+)(?:-SNAPSHOT)?</version>$"),
    "loom-n8n": ("integrations/n8n/package.json", r'^  "version": "([^"]+)",$'),
}


def _text(client: str) -> str:
    root, files = NAMED[client]
    return "\n".join((ROOT / root / f).read_text() for f in files)


def test_every_named_client_is_in_the_release_map_and_back() -> None:
    assert sorted(NAMED) == sorted(PER_ITEM_RELEASE)


@pytest.mark.parametrize("client", sorted(NAMED))
def test_each_client_sends_the_header_with_its_name(client: str) -> None:
    text = _text(client)
    assert re.search(r"x-loom-sdk", text, re.I), "sends no X-Loom-SDK"
    assert re.search(rf"[\"'`]{re.escape(client)}\b", text), f"names no {client}"


def test_every_client_directory_is_classified() -> None:
    roots = {
        str(p.relative_to(ROOT))
        for parent in ("integrations", "sdk")
        for p in (ROOT / parent).iterdir()
        if p.is_dir() and p.name != "testdata"
    }
    named = {root for root, _ in NAMED.values()}
    assert not named & set(OTHERS)
    assert sorted(roots | {"frontend"}) == sorted(named | set(OTHERS))
    assert all(why for why in OTHERS.values())


@pytest.mark.parametrize("client", sorted(PACKAGE_VERSIONS))
def test_the_version_in_a_header_is_its_packages(client: str) -> None:
    path, pattern = PACKAGE_VERSIONS[client]
    package = re.search(pattern, (ROOT / path).read_text(), re.M)
    sent = re.search(rf"[\"'`]{re.escape(client)}/([0-9][^\"'`]*)[\"'`]", _text(client))
    assert package and sent, (path, client)
    assert sent[1] == package[1]


def test_the_plugins_send_the_version_of_their_own_manifest() -> None:
    """The plugins and the hook package read their manifest when they send, and the hook
    package's is cut from the Claude Code plugin's."""
    versions = {
        json.loads((ROOT / path).read_text())["version"]
        for path in (
            "integrations/claude-code-plugin/.claude-plugin/plugin.json",
            "integrations/codex-plugin/.codex-plugin/plugin.json",
            "integrations/code-hook/code-hook.json",
        )
    }
    assert len(versions) == 1
