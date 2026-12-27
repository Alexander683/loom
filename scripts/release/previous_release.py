#!/usr/bin/env python3
"""Write `tests/fixtures/previous_release.json`: each first-party client's name and the
highest version any release tag gives it, read from the tags' trees, and the read-only ops
the newest tag's clients post from the sources that read on their own.

`server/core/client_build.py` takes each client's per-item entry as the next minor above
that version, and `tests/unit/test_client_build.py` recomputes the entries from this file.
`tests/unit/test_per_item_census.py` checks the reads against
`client_build.EARLIER_AUTOMATIC_READS`. The file stays pinned so later servers keep the
entries: run by hand (`make previous-release`), never in CI. Standard library only.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "previous_release.json"

# A release tag: a final or a candidate.
_TAG = re.compile(r"v\d+\.\d+\.\d+(-rc\.\d+)?")
# Where each client names its version in a tree, and the pattern that reads it.
CLIENTS: dict[str, tuple[str, re.Pattern[str]]] = {
    "loom-go": ("sdk/go/client.go", re.compile(r'^const Version = "(?P<v>[^"]+)"$', re.M)),
    "loom-py": (
        "sdk/python/loom/_version.py",
        re.compile(r'^__version__ = "(?P<v>[^"]+)"$', re.M),
    ),
    "loom-ruby": (
        "sdk/ruby/lib/clickhouse/loom/version.rb",
        re.compile(r'^\s*VERSION = "(?P<v>[^"]+)"$', re.M),
    ),
    "loom-rust": ("sdk/rust/Cargo.toml", re.compile(r'^version = "(?P<v>[^"]+)"$', re.M)),
    "loom-ts": (
        "sdk/typescript/package.json",
        re.compile(r'^  "version": "(?P<v>[^"]+)",$', re.M),
    ),
}


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout


def _release(version: str) -> tuple[int, int, int]:
    """A version as (major, minor, patch), its suffix dropped."""
    major, minor, patch = (re.split(r"[-+]", version, maxsplit=1)[0].split(".") + ["0"])[:3]
    return int(major), int(minor), int(patch)


def _version_at(tag: str, path: str, pattern: re.Pattern[str]) -> str | None:
    """The version `path` names in `tag`'s tree; None where the tree has no such file."""
    shown = subprocess.run(
        ["git", "show", f"{tag}:{path}"], cwd=ROOT, capture_output=True, text=True
    )
    if shown.returncode != 0:
        return None
    match = pattern.search(shown.stdout)
    return match["v"] if match else None


def highest() -> dict[str, str]:
    """Each client's highest version over every release tag that names one."""
    tags = [t for t in _git("tag", "--list", "v*").split() if _TAG.fullmatch(t)]
    found: dict[str, str] = {}
    for tag in tags:
        for client, (path, pattern) in CLIENTS.items():
            version = _version_at(tag, path, pattern)
            held = found.get(client)
            if version and (held is None or _release(version) > _release(held)):
                found[client] = version
    return dict(sorted(found.items()))


# The sources of a release that read on their own: the coding-agent plugin's hooks and
# library (the Codex plugin carries a copy), the other hook packages, the SDKs' framework
# integrations and sessions, the Java conversation window its chat memories read through,
# and the n8n chat memory. A test beside them is no client.
READERS = (
    "integrations/claude-code-plugin/hooks/*.mjs",
    "integrations/claude-code-plugin/lib/*.mjs",
    "integrations/cline/hooks/*",
    "integrations/cursor/*.sh",
    "integrations/grep-shim/lib/*.mjs",
    "integrations/n8n/nodes/LoomMemory/*.ts",
    "sdk/java/src/main/java/com/clickhouse/loom/ConversationWindow.java",
    "sdk/python/loom/integrations/*.py",
    "sdk/python/loom/session.py",
    "sdk/typescript/src/integrations/*.ts",
    "sdk/typescript/src/session.ts",
)
_TEST = re.compile(r"(^|/)test_|\.test\.")
# An op a source names: a quoted name, a `/v1/` path, or a client method chain
# (`client.memory.search(`).
_QUOTED = re.compile(r"""["'`]([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)["'`]""")
_PATH = re.compile(r"/v1/([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+)")
_CHAIN = re.compile(r"\.([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)\(")


def read_only_ops(tag: str) -> set[str]:
    """The ops `tag`'s Python SDK marks read-only (`OpSpec.read_only`, its last field)."""
    tree = ast.parse(_git("show", f"{tag}:sdk/python/loom/ops.py"))
    table = next(
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "OPS"
    )
    assert isinstance(table, ast.Dict)
    out = set()
    for key, spec in zip(table.keys, table.values, strict=True):
        assert isinstance(key, ast.Constant) and isinstance(spec, ast.Call)
        flag = next((k.value for k in spec.keywords if k.arg == "read_only"), None)
        flag = flag if flag is not None else spec.args[-1]
        if isinstance(flag, ast.Constant) and flag.value is True:
            out.add(str(key.value))
    return out


def automatic_reads(tag: str) -> list[str]:
    """The read-only ops `tag`'s sources that read on their own name (`READERS`)."""
    ops = read_only_ops(tag)
    files = [
        f
        for f in _git("ls-tree", "-r", "--name-only", tag).split()
        if any(fnmatch.fnmatch(f, g) for g in READERS) and not _TEST.search(f)
    ]
    named: set[str] = set()
    for f in files:
        text = _git("show", f"{tag}:{f}")
        named |= set(_QUOTED.findall(text)) | set(_PATH.findall(text))
        named |= {f"{plane}.{verb}" for plane, verb in _CHAIN.findall(text)}
    return sorted(named & ops)


def main() -> int:
    clients = highest()
    if set(clients) != set(CLIENTS):
        print(f"no release tag names {sorted(set(CLIENTS) - set(clients))}", file=sys.stderr)
        return 1
    tag = max(
        (t for t in _git("tag", "--list", "v*").split() if re.fullmatch(r"v\d+\.\d+\.\d+", t)),
        key=lambda t: _release(t[1:]),
    )
    reads = {"tag": tag, "ops": automatic_reads(tag)}
    held = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps({**held, "clients": clients, "reads": reads}, indent=2) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {clients}, {len(reads['ops'])} reads of {tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
