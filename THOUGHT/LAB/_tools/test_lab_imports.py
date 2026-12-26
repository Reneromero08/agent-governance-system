"""No imported experiment or package initializer, even when the local name collides."""
import ast
from pathlib import Path
from unittest.mock import patch

import pytest

from _lib.env_paths import lab_root
from _lib.runtime.imports import origin, path_edits, plan
from _tools import lab, lab_inventory


def test_templates_and_cli_do_not_execute_drivers(capsys):
    root = lab_root()
    for name in ("run", "figure", "proof", "cartridge", "measurement"):
        argv, paths = plan(root, f"_tools/templates/{name}.py")
        assert argv[1:] == ["-E", "-s", "-B", "-m", "_tools.templates." + name]
        assert paths and all((root / p).is_file() for p in paths.values())
        if name == "cartridge":
            assert paths["CAT_CAS._lib.holo_schema"] == Path("CAT_CAS/_lib/holo_schema.py")
    with patch.object(lab, "launch", side_effect=AssertionError):
        assert lab.main(["imports", "_tools/templates/run.py"]) == 0
        assert "_tools.templates.measurement -> _tools/templates/measurement.py" in capsys.readouterr().out
        assert lab.main(["imports", "../run.py"]) == 1
        assert "Import check failed" in capsys.readouterr().err


def test_never_import_ancestors_and_prevent_namespace_hijack(tmp_path):
    lane = tmp_path / "lane"
    lane.mkdir()
    script = lane / "run.py"
    script.write_text("from .helper import f\nraise AssertionError")
    (lane / "helper.py").write_text("raise AssertionError")
    argv, origins = plan(tmp_path, "lane/run.py", search=[])
    assert argv[-1] == "lane.run"
    assert origins == {"lane.helper": Path("lane/helper.py")}
    other = tmp_path / "other"
    (other / "lane").mkdir(parents=True)
    (other / "lane/__init__.py").write_text("raise AssertionError")
    with pytest.raises(ValueError, match="Shadowed"):
        plan(tmp_path, "lane/run.py", search=[str(other)])
    (lane / "__init__.py").write_text("raise AssertionError")
    assert plan(tmp_path, "lane/run.py", search=[str(other)])[0] == argv
    script.write_text("import helper")
    with pytest.raises(ValueError, match="relative import"):
        plan(tmp_path, "lane/run.py", search=[])
    script.write_text("from .absent import f")
    with pytest.raises(ValueError, match="Missing"):
        plan(tmp_path, "lane/run.py", search=[])
    with pytest.raises(ValueError, match="module name"):
        origin(tmp_path, "lane..run", search=[])


@pytest.mark.parametrize("code", [
    "import sys as s\ns.path.insert(0, 'x')", "from sys import path as p\np += ['x']",
    "import sys\nsys.path[:] = []", "import sys\ndel sys.path[0]",
    "import sys\nsys.path.extend(['x'])", "import sys\nsys.path = []",
])
def test_preflight_and_graph_agree_on_path_edits(tmp_path, code):
    script = tmp_path / "run.py"
    script.write_text(code)
    tree = ast.parse(code)
    assert path_edits(tree) == [2]
    row, = lab_inventory.imports("run.py", tree, {})
    assert (row["line"], row["kind"]) == (2, "sys.path edit")
    with pytest.raises(ValueError, match="mutation at run.py:2"):
        plan(tmp_path, "run.py", search=[])


def test_shared_inputs_need_a_unique_indexed_target():
    tree = ast.parse("from _lib.numerics.geometry import gen_transforms\nimport sys\nx = sys.path[:]")
    src = "_lib/numerics/geometry.py"
    row, = lab_inventory.imports("run.py", tree, {src})
    assert row["kind"] == "shared import" and row["target"] == src
    assert not list(lab_inventory.imports("run.py", tree, {src, "_lib/numerics/geometry/__init__.py"}))
    assert not list(lab_inventory.imports("run.py", tree, set()))
