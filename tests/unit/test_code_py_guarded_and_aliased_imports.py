"""Python imports written around a dependency: every branch of a module
guard (if / elif / else, try / except / else / finally) imports and defines
at module level, and a call through `from m import f as g` binds `m`'s `f`,
never a namesake called `g` and never a library's `f`."""

from __future__ import annotations

import pytest

pytest.importorskip("tree_sitter_python")

from server.code.app.index.ingest_parse import parse_file
from server.code.domain.extract.edges_treesitter import collect_call_names, extract_edges_and_misses
from server.code.domain.extract.lang_python import resolve_imports
from server.code.domain.extract.name_scope import gate_name_table

GUARDED = (
    b"import os\n"
    b"if os.name == 'nt':\n"
    b"    from .win import backend\n"
    b"elif os.name == 'java':\n"
    b"    from .jvm import backend\n"
    b"else:\n"
    b"    from .posix import backend\n"
    b"try:\n"
    b"    import fastjson as json\n"
    b"except ImportError:\n"
    b"    from . import slowjson as json\n"
    b"\n"
    b"    def fallback():\n"
    b"        return 0\n"
    b"else:\n"
    b"    from .speedups import accel\n"
    b"finally:\n"
    b"    from .cleanup import done\n"
)


def test_every_branch_of_a_module_guard_is_an_include() -> None:
    pf = parse_file("app/compat.py", GUARDED)
    assert pf is not None
    for spec in (".win", ".jvm", ".posix", "fastjson", ".", ".slowjson", ".speedups", ".cleanup"):
        assert spec in pf.includes, (spec, pf.includes)


def test_a_definition_in_an_except_clause_is_a_module_symbol() -> None:
    pf = parse_file("app/compat.py", GUARDED)
    assert pf is not None
    assert "app.compat::fallback" in {s.qualified_name for s in pf.symbols}


FILES = {
    "pkg/__init__.py": b"",
    "pkg/impl.py": b"def helper():\n    return 1\n",
    "other/fast.py": b"def fast():\n    return 2\n",
    "app/main.py": (
        b"from pkg.impl import helper as fast\n"
        b"from requests import get as fetch\n"
        b"\n"
        b"\n"
        b"def run():\n"
        b"    fast()\n"
        b"    fetch()\n"
    ),
    "app/fetch.py": b"def get():\n    return 3\n",
}


def _calls(*, restricted: bool = False) -> dict[str, str | None]:
    parsed = {rel: parse_file(rel, src) for rel, src in FILES.items()}
    names: dict[str, list[tuple[str, str, str]]] = {}
    for pf in parsed.values():
        assert pf is not None
        for s in pf.symbols:
            names.setdefault(s.name, []).append((s.id, s.qualified_name, s.kind))
    pf = parsed["app/main.py"]
    assert pf is not None
    pf.includes = list(resolve_imports("app/main.py", list(pf.includes), set(FILES)))
    if restricted:
        # A per-file lookup only reads the names requested for this caller.
        wanted = collect_call_names(pf)
        names = {key: rows for key, rows in names.items() if key in wanted}
    edges, misses = extract_edges_and_misses(
        pf, gate_name_table(names, "python"), None, None, {"py_present": set(FILES)}
    )
    by_line = {e.line: e.to_qualified_name for e in edges if e.edge_kind == "calls"}
    assert not any(getattr(m, "line", 0) == 6 for m in misses)
    return {"fast": by_line.get(6), "fetch": by_line.get(7)}


def test_an_aliased_member_binds_the_imported_definition_not_the_aliass_namesake() -> None:
    assert _calls()["fast"] == "pkg.impl::helper"


def test_an_aliased_library_member_binds_no_repository_namesake() -> None:
    # `get` is defined in the repository, but this `get` is the library's
    assert _calls()["fetch"] is None


def test_per_file_lookup_binds_the_same_renamed_import_as_the_full_table() -> None:
    assert _calls(restricted=True) == _calls()


def test_collect_the_declaration_of_a_called_alias_even_when_the_alias_is_noise() -> None:
    pf = parse_file(
        "pkg/consumer.py",
        b"from .codec import unpack as get, pack as send\ndef read():\n    return get()\n",
    )
    assert pf
    names = collect_call_names(pf)
    assert {"get", "unpack"} <= names
    assert "pack" not in names


@pytest.mark.parametrize(
    "statement",
    [
        "def read(client): return client.convert()",
        "def read(): return make().convert()",
        "def read(convert): return convert()",
        "def read():\n    convert = factory()\n    return convert()",
        "convert = factory()\ndef read(): return convert()",
        "from .other import another as convert\ndef read(): return convert()",
        "from .other import *\ndef read(): return convert()",
        "def swap():\n    global convert\n    convert = factory()\ndef read(): return convert()",
    ],
)
def test_do_not_expand_unused_or_shadowed_aliases(statement: str) -> None:
    pf = parse_file(
        "pkg/tools.py", ("from .codec import unpack as convert\n" + statement + "\n").encode()
    )
    assert pf
    assert "unpack" not in collect_call_names(pf)


def test_redundant_parentheses_preserve_a_renamed_call() -> None:
    pf = parse_file(
        "pkg/mod.py", b"from .codec import unpack as convert\ndef read(): return (convert)()\n"
    )
    assert pf
    assert {"convert", "unpack"} <= collect_call_names(pf)


@pytest.mark.parametrize("shadow", ["def run(slow):", "def run():\n    slow = lambda: 2"])
def test_a_declared_name_does_not_authorize_a_shadowed_alias(shadow: str) -> None:
    source = (
        "from pkg.impl import helper as fast\n"
        "from pkg.other import helper as slow\n"
        f"{shadow}\n    fast()\n    slow()\n"
    )
    pf = parse_file("app/main.py", source.encode())
    assert pf
    names = collect_call_names(pf)
    assert {"fast", "slow"} <= names
    assert "helper" not in names


def test_two_safe_aliases_can_share_the_declaration_name() -> None:
    pf = parse_file(
        "app/main.py",
        b"from pkg.impl import helper as fast\nfrom pkg.other import helper as slow\ndef run():\n    fast()\n    slow()\n",
    )
    assert pf
    assert {"fast", "slow", "helper"} <= collect_call_names(pf)


@pytest.mark.parametrize(
    "expr",
    [
        "[fast() for fast in funcs]",
        "{fast() for fast in funcs}",
        "{name: fast() for name, fast in funcs}",
        "[fast() for _, [fast, *others] in funcs]",
    ],
)
def test_a_comprehension_target_cannot_bind_to_an_outer_import(expr: str) -> None:
    source = (
        "from pkg.impl import helper as fast\n"
        f"def run(funcs):\n    result = {expr}\n    return fast, result\n"
    )
    pf = parse_file("app/main.py", source.encode())
    assert pf
    assert "helper" not in collect_call_names(pf)
