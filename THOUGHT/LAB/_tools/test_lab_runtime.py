import ast
from contextlib import redirect_stderr
from hashlib import sha256
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from _lib import runtime
from _tools import lab, lab_inventory


class RuntimeTests(unittest.TestCase):
    def test_catalog_imports_no_driver_and_graph_tracks_every_target(self):
        tree = ast.parse(Path(lab.__file__).read_bytes())
        indexed = {t.module.replace(".", "/") + ".py" for t in lab.TARGETS.values()}
        rows = list(lab_inventory.imports("_tools/lab.py", tree, indexed))
        expected = {"launcher " + name: target.module.replace(".", "/") + ".py"
                    for name, target in lab.TARGETS.items()}
        self.assertEqual({r["kind"]: r["target"] for r in rows}, expected)
        with patch.object(runtime.subprocess, "run") as run:
            for t in lab.TARGETS.values():
                runtime._module(t)
            run.assert_not_called()

    def test_reject_unknown_module_options_and_destination(self):
        with self.assertRaises(ValueError):
            runtime.command(runtime.Target("any.driver", "unregistered"))
        with self.assertRaises(ValueError):
            runtime.command(lab.TARGETS["catos-lean"])
        with self.assertRaises(ValueError):
            runtime.command(lab.TARGETS["qcat"], build_dir=".")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            lab.main(["run", "anonymous", "--run"])

    def test_preflight_missing_package_cannot_be_silently_skipped(self):
        target = runtime.Target("_tools.lab", "", packages=("_lab_nonexistent_probe_07253",))
        with self.assertRaisesRegex(RuntimeError, "Missing packages"):
            runtime.launch(target)

    def test_subprocess_isolated_and_exit_propagated(self):
        with patch.object(runtime.subprocess, "run", return_value=Mock(returncode=13)) as run:
            self.assertEqual(lab.main(["run", "catos"]), 13)
        run.assert_called_once_with([sys.executable, "-E", "-s", "-B", "-m", "_tools.catos_replay"],
                                    cwd=runtime.lab_root())

    def test_failed_or_redirected_import_restores_parent(self):
        test = Path(__file__).resolve()
        digest = sha256(test.read_bytes()).hexdigest()
        rel = test.relative_to(runtime.lab_root())
        name = "_dummy_reviewed_helper"
        previous = object()
        saved = sys.path[:]

        def invoke(fail):
            def runner(_):
                self.assertNotIn(name, sys.modules)
                sys.modules[name] = Mock(__file__=lab.__file__)
                sys.path.insert(0, "injected")
                if fail:
                    raise RuntimeError("import failed")
                return {"helper": sys.modules[name]}
            return runtime.load_reviewed(rel, digest, runner=runner, modules={name: ("helper", rel, digest)})

        with patch.dict(sys.modules, {name: previous}):
            for fail, error in ((True, RuntimeError), (False, ValueError)):
                with self.assertRaises(error):
                    invoke(fail)
                self.assertIs(sys.modules[name], previous)
                self.assertEqual(sys.path, saved)

    def test_path_assumptions_do_not_leak_local_strings(self):
        tree = ast.parse("sys.path.insert(0, 'lib')\nroot = '/home/example/lab'\nxs.append(42)")
        rows = list(lab_inventory.imports("a.py", tree, {}))
        self.assertCountEqual([r["kind"] for r in rows], ["sys.path edit", "local path"])
        self.assertNotIn("example", str(rows))
