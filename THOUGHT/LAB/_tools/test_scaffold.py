import ast
import json
from pathlib import Path
from unittest.mock import Mock, patch

import pytest

from _lib.experiments import starter
from _tools import scaffold
from _tools.templates import run


def test_all_recipes_have_module_origins_and_no_result():
    for kind, output in run.OUTPUT.items():
        files = scaffold.sources(kind)
        assert output not in files
        for name, data in files.items():
            if not name.endswith(".py"):
                continue
            for n in ast.walk(ast.parse(data)):
                if isinstance(n, ast.ImportFrom) and n.level:
                    assert n.level == 1 and n.module + ".py" in files
        assert b"from _lib.experiments.starter import main" in files["run.py"]
        assert b"sys.path" not in files["run.py"]


def test_preview_and_conflicts_do_not_write():
    with patch.object(Path, "mkdir") as mkdir, patch.object(scaffold, "create_once") as save:
        scaffold.scaffold("proof", "CAT_CAS/example_study")
        for name in ("CAT_CAS/active", "_tools/example", "CAT_CAS/../x", "CAT_CAS/class", "/tmp/name"):
            with pytest.raises(ValueError):
                scaffold.scaffold("proof", name, create=True)
        mkdir.assert_not_called()
        save.assert_not_called()
        scaffold.scaffold("proof", "CAT_CAS/example_study", create=True)
        mkdir.assert_called_once_with()
        assert save.call_count == 3


def test_no_missing_capture_on_default_replay():
    root = Path(run.__file__).parent
    callback = Mock()
    with pytest.raises(ValueError):
        starter.run(root, "unknown.json", callback)
    callback.assert_not_called()
    assert starter.run(root, "readings.json", lambda p: json.loads((p / "readings.json").read_bytes())).exists()
