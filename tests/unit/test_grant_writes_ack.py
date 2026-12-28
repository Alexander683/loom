"""Every write of a grant row under server/ is classed by what it does to a source read
by every reader of its collection.

A grant that adds a person who reads widens such a source past the reader count its
acknowledgement names. Each write that can add one takes the renewal pair before it
(`pair`), files a request an admin decides through the pair instead (`request`), or
stamps the source due before and after it (`stamp`); `backstop` stamps after a pair or a
request, `no_reader` adds no person who reads, and `stamp_by_caller` is a helper whose
callers differ, each named. The test finds every site by an AST walk: an `insert_row` or
`insert_rows` call on a name bound to `server.identity.store.grants` under any alias,
and an `.insert("loom.namespace_grants", ...)` on any client outside that module, whose
own two are the bodies of `insert_row` and `insert_rows`. A site the list lacks, or a
listed site that is gone, fails.
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_STORE = "server.identity.store.grants"
_STORE_FILE = "server/identity/store/grants.py"
_TABLE = "loom.namespace_grants"

_CLASSES = frozenset({"pair", "request", "stamp", "backstop", "no_reader", "stamp_by_caller"})

# (file, enclosing function) -> (class, why) for each site, as many as the function holds.
SITES: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("server/identity/app/grants.py", "_write_grant"): [
        (
            "pair",
            "grants.create and an invitation's immediate grant renew before store_grant; an "
            "accepted invitation's grant is stamped by store_grant before and after it",
        )
    ],
    ("server/identity/app/grants.py", "_decide_request"): [
        ("pair", "an approval renews before its claim and stamps after its row"),
        ("no_reader", "a reject of a request with no base access tombstones the row"),
        ("no_reader", "a reject of an elevation keeps the base role"),
    ],
    ("server/identity/app/grants.py", "adopt_namespace"): [
        ("stamp", "the adopting admin is stamped before and after the insert")
    ],
    ("server/identity/app/grants.py", "_write_revoke"): [("no_reader", "a revoke")],
    ("server/identity/app/grants.py", "revoke_subject"): [("no_reader", "a revoke")],
    ("server/identity/app/grants.py", "forget_granter"): [
        ("no_reader", "a granted_by rewrite of a live grant")
    ],
    ("server/identity/app/namespace_membership.py", "_join"): [
        ("request", "a pending row reads nothing until an admin approves it through the pair"),
        ("request", "an elevation's request keeps the role held, which already reads"),
        (
            "backstop",
            "an ungated join that would widen an acknowledged source is gated instead; one "
            "written at once is stamped after its claim",
        ),
    ],
    ("server/identity/app/namespace_membership.py", "_drop"): [("no_reader", "a leave")],
    ("server/identity/app/namespace_snapshot.py", "handle_namespace_restore"): [
        ("stamp", "the restored grants are stamped before and after the insert")
    ],
    ("server/identity/app/namespace.py", "insert_admin_grant"): [
        (
            "stamp_by_caller",
            "namespace.restore stamps around it; namespace.register, a collection's create "
            "and an autoregistration grant the creator on a namespace it makes",
        )
    ],
    ("server/identity/app/registration.py", "grant_self_admin"): [
        ("no_reader", "the creator's admin grant on a namespace it makes")
    ],
    ("server/auth/self_signup.py", "write"): [
        ("no_reader", "a new account's admin grant on the namespace its sign-up makes")
    ],
    ("server/identity/app/account_admin.py", "_carry_revoked"): [
        ("no_reader", "revoked rows carried to a linked account")
    ],
    ("server/identity/app/claim_release.py", "_release"): [
        ("no_reader", "tombstones of a released namespace's grants")
    ],
    ("server/identity/app/token_grants.py", "grant_restricted_to_token"): [
        ("no_reader", "a token's service account, which no acknowledgement counts")
    ],
    ("server/identity/app/token_grants.py", "revoke_token_grants"): [("no_reader", "a revoke")],
    ("server/code/app/index/maintainers.py", "_write_grants"): [
        ("stamp", "sync_repo_maintainers stamps the copied admins before and after its stages")
    ],
    ("server/cli/instance_import.py", "_write_grants"): [
        ("stamp", "each org's imported grants are stamped before and after its write")
    ],
}


def _bound_names(tree: ast.AST) -> set[str]:
    """The names a module binds the grants store module to, under any alias."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.asname or a.name for a in node.names if a.name == _STORE}
        elif isinstance(node, ast.ImportFrom) and node.module == "server.identity.store":
            names |= {a.asname or a.name for a in node.names if a.name == "grants"}
    return names


def _enclosing(tree: ast.AST, line: int) -> str:
    best: ast.AST | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and (
            node.lineno <= line <= (node.end_lineno or node.lineno)
        ):
            if best is None or node.lineno > best.lineno:  # type: ignore[attr-defined]
                best = node
    return best.name if isinstance(best, ast.FunctionDef | ast.AsyncFunctionDef) else "<module>"


def sites_in(rel: str, source: str) -> list[tuple[str, str]]:
    """Each grant write in the module at `rel` as (file, enclosing function), in order."""
    tree = ast.parse(source)
    bound = _bound_names(tree)
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        f = node.func
        on_store = (
            f.attr in ("insert_row", "insert_rows")
            and isinstance(f.value, ast.Name)
            and f.value.id in bound
        )
        on_table = (
            f.attr == "insert"
            and rel != _STORE_FILE
            and bool(node.args)
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == _TABLE
        )
        if on_store or on_table:
            found.append((node.lineno, (rel, _enclosing(tree, node.lineno))))
    return [site for _, site in sorted(found)]


def _all_sites() -> Counter[tuple[str, str]]:
    found: Counter[tuple[str, str]] = Counter()
    for path in sorted((ROOT / "server").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        found.update(sites_in(rel, path.read_text(encoding="utf-8")))
    return found


def _listed() -> Counter[tuple[str, str]]:
    return Counter({key: len(entries) for key, entries in SITES.items()})


def test_every_grant_write_is_classed() -> None:
    found, listed = _all_sites(), _listed()
    unlisted = sorted((found - listed).elements())
    gone = sorted((listed - found).elements())
    assert not unlisted, f"grant writes with no class in SITES: {unlisted}"
    assert not gone, f"SITES lists grant writes that are gone: {gone}"


def test_each_class_is_known_and_says_why() -> None:
    for key, entries in SITES.items():
        for cls, why in entries:
            assert cls in _CLASSES, (key, cls)
            assert why.strip(), key


def test_an_aliased_store_write_is_found() -> None:
    source = (
        "from server.identity.store import grants as grants_repo\n"
        "async def f():\n"
        "    await grants_repo.insert_row({})\n"
    )
    assert sites_in("server/x.py", source) == [("server/x.py", "f")]


def test_a_store_imported_as_grants_is_found() -> None:
    source = (
        "from server.identity.store import grants\n"
        "async def g():\n"
        "    await grants.insert_rows([])\n"
    )
    assert sites_in("server/x.py", source) == [("server/x.py", "g")]


def test_a_client_insert_into_the_table_is_found() -> None:
    source = "async def h(client):\n    await client.insert('loom.namespace_grants', [])\n"
    assert sites_in("server/x.py", source) == [("server/x.py", "h")]


def test_an_unlisted_site_fails_the_census() -> None:
    source = (
        "import server.identity.store.grants as g\nasync def k():\n    await g.insert_row({})\n"
    )
    found = Counter(sites_in("server/fixture.py", source))
    assert found - _listed() == Counter({("server/fixture.py", "k"): 1})


def test_the_store_bodies_are_not_sites() -> None:
    path = ROOT / _STORE_FILE
    assert sites_in(_STORE_FILE, path.read_text(encoding="utf-8")) == []
