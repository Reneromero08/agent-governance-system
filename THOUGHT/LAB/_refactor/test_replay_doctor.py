"""Exercise the real HOLO path declarations without running the experiments."""
import ast
from contextlib import redirect_stderr
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from _refactor import holo_replay as holo, replay_doctor as doctor


class HoloTests(unittest.TestCase):
    def test_all_reviewed_imports_bind_to_the_real_checkout(self):
        approved = holo.sources()
        self.assertEqual(len(approved), 24)
        rows = list(holo.inspect())
        self.assertFalse([r for r in rows if "error" in r])
        self.assertEqual({r["path"] for r in rows}, set(map(str, approved)))
        # Resolve just literals and joins in the import setup. No script imports or evaluation.
        for path, digest in approved.items():
            with self.subTest(path=path):
                tree, row = holo.prepare(path, digest)
                bindings = {}

                def literal(node):
                    if isinstance(node, ast.Name):
                        return bindings[node.id]
                    if isinstance(node, ast.Call) and ast.unparse(node.func) == "Path":
                        return Path(ast.literal_eval(node.args[0]))
                    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
                        return literal(node.left) / ast.literal_eval(node.right)
                    self.fail(ast.dump(node))

                found = []
                for stmt in tree.body:
                    if isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) in ("REPO", "_holo_path"):
                        bindings[ast.unparse(stmt.targets[0])] = literal(stmt.value)
                    if isinstance(stmt, ast.Expr) and ast.unparse(stmt).startswith("sys.path.insert(0, str("):
                        expr = stmt.value.args[1].args[0]
                        if "compression" in ast.unparse(expr) or ast.unparse(expr) == "_holo_path":
                            found.append(literal(expr) / "holo_core.py")
                self.assertEqual(found, [holo.LAB / holo.CORE])
                self.assertTrue(row["symbols"])
                self.assertNotIn(holo.LOOKUP.decode(), ast.unparse(tree))

    def test_rejects_changes_and_unregistered_paths(self):
        path = next(iter(holo.sources()))
        with self.assertRaisesRegex(ValueError, "Unreviewed"):
            holo.prepare(path, "0" * 64)
        for bad in ("/other", "../outside.py", "CAT_CAS/unknown.py", "_refactor/../" + str(path)):
            with self.assertRaises(ValueError):
                doctor.build(set(), bad)
        with patch.object(Path, "resolve", return_value=Path("/elsewhere")):
            with self.assertRaisesRegex(ValueError, "redirected"):
                holo.read(path)

    def test_run_passes_original_filename_and_cannot_run_by_default(self):
        path = next(p for p in holo.sources() if p.name == "1_permutation_sieve.py")
        with patch.object(holo, "check_api"), patch.object(holo, "exec", create=True) as launch, \
             patch.object(sys, "argv", ["holo_replay.py"]), patch.object(sys, "path", sys.path[:]), \
             patch.dict(sys.modules), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                holo.main()
            launch.assert_not_called()
            sys.argv.extend(["--run", str(path)])
            holo.main()
            launch.assert_called_once()
            code, env = launch.call_args.args
            self.assertEqual(code.co_filename, str(holo.LAB / path))
            self.assertEqual(env["__file__"], code.co_filename)
            self.assertEqual(env["__name__"], "__main__")
            self.assertEqual(sys.argv, [code.co_filename])
            self.assertEqual(sys.path[0], str((holo.LAB / path).parent))

    def test_guarded_imports_and_absent_local_inputs_stay_visible(self):
        target = next(p for p in holo.sources() if p.name == "unified_moire_shor.py")
        row, = doctor.build(set(), str(doctor.audit.LAB / target))["holo"]
        self.assertFalse(row["indexed_import"])
        self.assertIn("project", row["symbols"])
        with patch.object(Path, "exists", return_value=False):
            paths = list(holo.inputs(target, b"gold_pairs_quick.pt qwen_0.5b"))
        self.assertEqual(len(paths), 2)
        with self.assertRaises(ValueError):
            doctor.build(set(), "holo", full=True)


class ReplayTests(unittest.TestCase):
    def test_pin_types_and_live_coverage_are_independent(self):
        name = "partial_trust"
        saved = {"recorded": {"driver.py": "a"}, "supplemental": {"helper.py": "b"},
                 "support": {"data.json": "c"}}
        audit = doctor.audit
        with patch.object(audit, "read_manifest", return_value=saved), \
             patch.object(audit, "verify_history", return_value=3), \
             patch.object(audit.graph, "regular", side_effect=lambda p: p.name != "data.json"), \
             patch.object(audit.graph, "digest", side_effect=lambda p: "a" if p.name == "driver.py" else "x"), \
             patch.object(audit, "changes", return_value=["new supplemental: another.py"]), \
             patch.object(audit, "live") as scan:
            row, = doctor.build(set(), name)["cases"]
            scan.assert_not_called()
            self.assertNotIn("coverage", row)
            self.assertEqual([d["kind"] for d in row["differences"]], ["supplemental", "support"])
            self.assertIsNone(row["differences"][1]["current"])
            result = doctor.build(set(), name, full=True)
            self.assertEqual(result["cases"][0]["coverage"], ["new supplemental: another.py"])
            self.assertIn("Full coverage | 0/1", "\n".join(doctor.display(result, 3)))

    def test_history_failure_never_prints_a_live_success(self):
        with patch.object(doctor.audit, "read_manifest", side_effect=ValueError("bad revision")):
            report = doctor.build(set(), "partial_trust")
        text = "\n".join(doctor.display(report, 3))
        self.assertIn("unverified", text)
        self.assertNotIn("1/1 match", text)
