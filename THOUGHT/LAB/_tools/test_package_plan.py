import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from _lib.env_paths import lab_root
from _lib.runtime import packages
from _tools.lab_inventory import packages as candidates


def test_transitive_package_resolution_and_mutation_rejection():
    root = lab_root()
    entry = "_tools/templates/measurement.py"
    _, modules = packages.package_plan(root, entry)
    assert modules["_lib.env_paths"] == Path("_lib/env_paths.py")
    assert modules["_lib"] == Path("_lib/__init__.py")
    assert modules["_lib.experiments"] == Path("_lib/experiments/__init__.py")
    read = Path.read_bytes
    for name in ("_lib/__init__.py", "_lib/env_paths.py"):
        def changed(path):
            if path == root / name:
                return b"import sys\nsys.path.insert(0,'x')\nraise RuntimeError"
            return read(path)
        with patch.object(Path, "read_bytes", changed), pytest.raises(ValueError, match="mutation"):
            packages.package_plan(root, entry)


def test_historical_paths_are_only_candidates():
    code = """import sys
sys.path.insert(0,str(Path("../sibling").resolve()))
from common import guard
sys.path.insert(0, str(Path(__file__).parent.parent / "other"))
from prior import load
sys.path.append(unknown())
"""
    targets = {"lane/sibling/common.py", "lane/other/prior.py"}
    rows = list(candidates("lane/study/run.py", ast.parse(code), targets))
    assert [(r["line"], r["kind"]) for r in rows] == [
        (2, "assumes driver cwd candidate"), (4, "file-relative candidate"), (6, "unresolved path edit")]
    assert {r["target"] for r in rows[:2]} == targets
    targets.add("lane/other/prior/__init__.py")
    assert sum(r["kind"].startswith("ambiguous") for r in
               candidates("lane/study/run.py", ast.parse(code), targets)) == 2


def test_unsafe_paths_never_become_package_routes():
    for expr in ('"/outside"', '"../../escape"', "dynamic()"):
        source = f"import sys\nsys.path.insert(0,{expr})\nimport common"
        row, = candidates("lane/run.py", ast.parse(source), {"escape/common.py", "/outside/common.py"})
        assert row["kind"] == "unresolved path edit"
