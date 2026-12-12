"""Offline checks for the read-only Lab dependency queries."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("impact", Path(__file__).with_name("impact.py"))
impact = importlib.util.module_from_spec(spec)
spec.loader.exec_module(impact)


class ImpactTests(unittest.TestCase):
    def test_live_imports_follow_two_hops_and_ignore_text_matches(self):
        sources = {
            "core.py": b"import test_driver",
            "helper.py": b"from core import run",
            "test_driver.py": b"# core\nimport helper",
            "notes.py": b"'helper calls core'",
        }
        names = b"\0".join(name.encode() for name in sources)
        matches = impact.subprocess.CompletedProcess([], 0, stdout=names)
        warnings = set()
        with patch.object(impact.subprocess, "check_output", return_value=names), \
             patch.object(impact.subprocess, "run", return_value=matches), \
             patch.object(Path, "read_bytes", lambda p: sources[p.name]):
            paths = list(impact.live_imports(Path("core.py"), 3, warnings))
        helper = (Path("helper.py"), 1)
        self.assertEqual(paths, [(helper,), ((Path("test_driver.py"), 2), helper)])
        self.assertFalse(warnings)

    def test_sibling_and_literal_imports(self):
        source = Path("a/test_driver.py")
        files = {Path("a/model.py"), Path("b/model.py"), Path("lib/solver.py")}
        imports = impact.imports(ast.parse(
            'import model\nfrom .model import run\n'
            'import_module("lib.solver")\nimportlib.import_module(".model", __package__)\n'
            'importlib.import_module(unknown)\n'
        ))
        found = {(impact.resolve(source, name, level, files), line)
                 for name, level, line in imports}
        self.assertEqual({pair for pair in found if pair[0]}, {
            (Path("a/model.py"), 1), (Path("a/model.py"), 2),
            (Path("lib/solver.py"), 3), (Path("a/model.py"), 4),
        })

    def test_indexed_path_checks_hashes_at_every_hop(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE projects (name, root_path);
            CREATE TABLE file_hashes (project, rel_path, sha256);
            CREATE TABLE nodes (id, project, file_path, name, start_line);
            CREATE TABLE edges (project, source_id, target_id, type, properties);
            INSERT INTO edges VALUES ('lab', 2, 1, 'CALLS', '{"line":20,"candidates":2}');
            INSERT INTO edges VALUES ('lab', 3, 2, 'CALLS', '{"line":30}');
            INSERT INTO edges VALUES ('lab', 1, 3, 'CALLS', '{}');
        """)
        db.execute("INSERT INTO projects VALUES ('lab', ?)", (str(impact.LAB),))
        target, middle, test = map(Path, ("_refactor/impact.py", "_lib/formula.py", "_refactor/test_impact.py"))
        for i, p in enumerate((target, middle, test), start=1):
            digest = hashlib.sha256((impact.LAB / p).read_bytes()).hexdigest()
            db.execute("INSERT INTO file_hashes VALUES ('lab', ?, ?)", (str(p), digest))
            db.execute("INSERT INTO nodes VALUES (?, 'lab', ?, 'f', 1)", (i, str(p)))
        warnings = set()

        def paths(depth):
            return list(impact.indexed_calls(db, target, "f", depth, warnings))

        self.assertEqual(paths(1), [((middle, "20?"),)])
        self.assertEqual(paths(4), [((middle, "20?"),), ((test, 30), (middle, "20?"))])
        db.execute("UPDATE file_hashes SET sha256 = '' WHERE rel_path = ?", (str(middle),))
        self.assertEqual(paths(4), [])
        self.assertIn(f"stale: {middle}", warnings)
        db.execute("UPDATE file_hashes SET sha256 = ''")
        with self.assertRaisesRegex(ValueError, "Refresh"):
            paths(4)


if __name__ == "__main__":
    unittest.main()
