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
    def test_review_requires_pinned_content(self):
        self.assertEqual(len(impact.reviewed_calls()), 44)
        with patch.object(impact, "CALL_REVIEW_SHA", "changed"):
            self.assertFalse(impact.reviewed_calls())

    def test_script_slot_and_wrapper_do_not_promote_arguments(self):
        text = """import subprocess, sys
HERE = Path(__file__).resolve().parent
def run(label, cmd):
    return subprocess.run(cmd)
def audit():
    root = HERE / 'scripts'
    run('check', [sys.executable, str(root / 'check.py'), str(root / 'data.py')])
    subprocess.run([sys.executable, str(root / 'direct.py')], cwd=HERE)
    subprocess.run([sys.executable, '-m', str(root / 'unknown.py')])
    subprocess.run([sys.executable, str(root / 'shell.py')], shell=True)
def unknown(HERE):
    subprocess.run([sys.executable, str(HERE / 'missing.py')])
"""
        def scan(code):
            return list(impact.invoked_scripts(ast.parse(code), Path("demo/run.py"), {}))

        direct = (Path("demo/scripts/direct.py"), 8)
        self.assertEqual(scan(text), [(Path("demo/scripts/check.py"), 7), direct])
        self.assertEqual(scan(text.replace("return subprocess.run", "cmd = other; return subprocess.run")), [direct])
        self.assertEqual(scan(text + "run = other"), [direct])
        self.assertFalse(scan(text + "subprocess = other"))

    def test_formula_catalog_does_not_hide_failure_or_skip_required_fixtures(self):
        path = impact.LAB / "FORMULA/active/v2_3/_meta/v23_gate.py"
        gate_spec = importlib.util.spec_from_file_location("gate", path)
        gate = importlib.util.module_from_spec(gate_spec)
        gate_spec.loader.exec_module(gate)
        for results in ([False, True], [True, False], [True, True]):
            with patch.object(gate, "_run", side_effect=results) as run:
                self.assertEqual(gate.check_catalog(Path("custom root")), all(results))
                self.assertEqual([c.args[0] for c in run.call_args_list], ["index_check", "schema_fixtures"])
                self.assertEqual(run.call_args_list[0].args[1][-3:], ["--root", "custom root", "--check"])
        with patch.object(gate, "_run", return_value=True) as run:
            self.assertTrue(gate.check_catalog(Path("custom root"), fixtures=False))
            run.assert_called_once()

    def test_builtin_filter_rejects_possible_shadowing(self):
        tree = ast.parse("print(hash(next(open(path))))")
        self.assertEqual(impact.bare_builtins(tree), {"print", "open", "next", "hash"})
        for binding in ("def open(): pass", "from io import open", "from io import *",
                        "import my_reader as open", "open = alt", "obj.open()", "def f(open): pass",
                        "exec(code)", "match value:\n case open: pass", "try: pass\nexcept Error as open: pass"):
            with self.subTest(binding=binding):
                self.assertFalse(impact.bare_builtins(ast.parse(binding + "\nopen(path)")))
        path = Path("_refactor/test_impact.py")
        with patch.object(Path, "read_bytes", return_value=b"open(path)"):
            self.assertFalse(impact.builtin_collision(impact.LAB, path, "stale", "open", {}))
            sha = hashlib.sha256(b"open(path)").hexdigest()
            self.assertTrue(impact.builtin_collision(impact.LAB, path, sha, "open", {}))

    def test_receipt_search_requires_reviewed_shim_and_default_layout(self):
        source = impact.HOLO_SHIM
        data = (impact.LAB.parents[1] / source).read_bytes()
        def loads(content):
            return list(impact.file_loads(ast.parse(content), source, data=content))
        with patch.dict(impact.os.environ, LAB_ROOT=""):
            self.assertEqual(loads(data), [(impact.PREFIX / "_lib/receipt.py", 72)])
            self.assertEqual(loads(data + b"\n"), [(None, 72)])
            with patch.object(Path, "is_file", return_value=True):
                self.assertEqual(loads(data), [(None, 72)])
            with patch.object(Path, "is_file", return_value=False):
                self.assertEqual(loads(data), [(None, 72)])
        with patch.dict(impact.os.environ, LAB_ROOT="/somewhere/else"):
            self.assertEqual(loads(data), [(None, 72)])

    def script_imports(self, sources, entry="new/main.py"):
        resolver = impact.ScriptImports(set(map(Path, sources)), impact.LAB)
        for name, text in sources.items():
            resolver.steps[Path(name)] = tuple(impact._script_steps(ast.parse(text)))
        return {(str(dest), line) for dest, line, _ in
                resolver.targets(Path(entry), ast.parse(sources[entry]))}

    def test_path_order_precedence_and_import_cache(self):
        sources = {"new/main.py": """here = Path(__file__).resolve().parent
sys.path.insert(1, str(here.parent / 'old'))
import run, local
sys.path.insert(0, str(here.parent / 'first'))
import run, fresh
""", "run.py": "", "new/local.py": "", "old/local.py": "", "old/run.py": "",
                   "first/run.py": "", "first/fresh.py": "", "new/fresh.py": ""}
        self.assertEqual(self.script_imports(sources), {("old/run.py", 3), ("new/local.py", 3),
                                                       ("old/run.py", 5), ("first/fresh.py", 5)})

    def test_path_export_cycle_and_deferred_import(self):
        sources = {"new/main.py": """from setup import value
from check import score
def select():
    from shared import test
""", "new/setup.py": """from base import HERE as folder
sys.path.insert(1, str(folder.parent / 'other'))
import shared
""", "new/base.py": "import setup\nHERE = Path(__file__).resolve().parent",
                   "other/shared.py": "", "other/check.py": ""}
        self.assertEqual(self.script_imports(sources), {("new/setup.py", 1), ("other/check.py", 2),
                                                       ("other/shared.py", 4)})

    def test_path_from_caller_requires_unique_resolution(self):
        sources = {"new/main.py": "from panel import value", "one/panel.py": "", "two/panel.py": "",
                   "new/first.py": """sys.path.insert(1, str(Path(__file__).parent.parent / 'one'))
import main
"""}
        self.assertEqual(self.script_imports(sources), {("one/panel.py", 1)})
        sources["new/second.py"] = sources["new/first.py"].replace("one", "two")
        self.assertEqual(self.script_imports(sources), set())

    def test_path_does_not_guess_by_name_or_look_ahead(self):
        sources = {"new/main.py": """if cond:
    sys.path.insert(0, str(Path(__file__).parent.parent / 'other'))
sys.path.insert(0, get_path())
import unique
sys.path.insert(0, str(Path(__file__).parent.parent / 'other'))
""", "other/unique.py": ""}
        self.assertEqual(self.script_imports(sources), set())

    def test_module_path_exports_resolve_imports_and_disambiguate_run_path(self):
        entry = Path("new/main.py")
        text = """import bench as env
sys.path.insert(0, str(env.HERE.parent / 'lib'))
from formalgen import certify
run_path(str(env.HERE / 'experiment.py'))
def shadow(env):
    run_path(env.HERE / 'experiment.py')
"""
        sources = {entry: text, Path("new/bench.py"): "HERE = Path(__file__).resolve().parent",
                   Path("new/experiment.py"): "", Path("lib/experiment.py"): "",
                   Path("lib/formalgen/__init__.py"): ""}
        resolver = impact.ScriptImports(set(sources), impact.LAB, read=lambda p: sources[p].encode())
        modules = {}
        tree = ast.parse(text)
        deps = list(resolver.targets(entry, tree, modules=modules, prefix=impact.PREFIX))
        self.assertIn((Path("lib/formalgen/__init__.py"), 3, "inferred"), deps)
        self.assertEqual(list(impact.file_loads(tree, impact.PREFIX / entry, modules)),
                         [(impact.PREFIX / "new/experiment.py", 4), (None, 6)])

    def test_imported_path_constants_support_aliases_and_guard_shadowing(self):
        entry = Path("new/main.py")
        provider = Path("new/base.py")
        source = "HERE = Path(__file__).parent\nROOT = HERE.parent / 'old'"
        load = "run_path(str(target))"
        use = "from base import ROOT as PREV\ntarget = PREV / 'run.py'\n"

        def resolve(main, helper=source):
            modules = {}
            resolver = impact.ScriptImports({entry, provider}, impact.LAB, read=lambda _: helper.encode())
            tree = ast.parse(main)
            list(resolver.targets(entry, tree, modules=modules, prefix=impact.PREFIX))
            return list(impact.file_loads(tree, impact.PREFIX / entry, modules))

        self.assertEqual(resolve(use + load), [(impact.PREFIX / "old/run.py", 3)])
        for main, helper in [(load + "\n" + use, source), (use + load, source + "\nROOT = unknown"),
                             (use + load, "ROOT = dynamic()"), (use + load, "ROOT = Path('/etc')"),
                             (use + "if flag: PREV = other\n" + load, source),
                             (use + "def test(target):\n    " + load, source)]:
            with self.subTest(main=main, helper=helper):
                self.assertIsNone(resolve(main, helper)[0][0])

    def test_loader_rejects_late_rebound_or_computed_module_paths(self):
        source = Path("new/main.py")
        load = "run_path(bench.HERE / 'experiment.py')"
        for main, export in [(load + "\nimport bench", "Path(__file__).parent"),
                             ("import bench\nbench = other\n" + load, "Path(__file__).parent"),
                             ("import bench\n" + load, "dynamic()")]:
            tree = ast.parse(main)
            modules = {}
            resolver = impact.ScriptImports({source, Path("new/bench.py")}, impact.LAB,
                                            read=lambda _: ("HERE = " + export).encode())
            list(resolver.targets(source, tree, modules=modules))
            line = main.splitlines().index(load) + 1
            self.assertEqual(list(impact.file_loads(tree, source, modules)), [(None, line)])

    def test_loader_wrapper_keeps_unknown_calls_and_rejects_shadowed_paths(self):
        code = """from pathlib import Path as _P
HERE = _P(__file__).parent
def load(name, path):
    target = HERE / path
    spec_from_file_location(name, target)
load("one", path="one.py")
"""
        def scan(text):
            return list(impact.file_loads(ast.parse(text), Path("new/main.py")))

        fixed = [(Path("new/one.py"), 6)]
        self.assertEqual(scan(code), fixed)
        for tail in ["load('two', dynamic())", "load('two', '../../two.py')", "other = load"]:
            self.assertEqual(scan(code + tail), fixed + [(None, 5)])
        self.assertEqual(scan(code + "load = other"), [(None, 5)])
        self.assertEqual(scan(code.replace("    target =", "    path = dynamic()\n    target =")), [(None, 6)])
        self.assertEqual(scan("experiment.run_path(a,b,c,d)"), [])

    def test_loader_script_tables_keep_partial_gaps(self):
        code = """HERE = Path(__file__).parent
def check():
    for name, flag in [('one', True), (dynamic(), False)]:
        run_path(HERE / (name + '.py'))
"""
        def scan(text):
            return list(impact.file_loads(ast.parse(text), Path("new/main.py")))

        self.assertEqual(scan(code), [(Path("new/one.py"), 4), (None, 4)])
        self.assertEqual(scan(code + "        name = other"), [(None, 4)])
        table = """HERE = Path(__file__).parent
@pytest.mark.parametrize('name', ['one', 'two'])
def check(name):
    run_path(HERE / (name + '.py'))
"""
        self.assertEqual(scan(table), [(Path("new/one.py"), 4), (Path("new/two.py"), 4)])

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
        key = (str(impact.PREFIX / middle), str(impact.PREFIX / target), "f",
               *(hashlib.sha256((impact.LAB / p).read_bytes()).hexdigest() for p in (middle, target)))
        with patch.object(impact, "reviewed_calls", return_value={key}):
            self.assertEqual(paths(4), [])
        with patch.object(impact, "reviewed_calls", return_value={key[:-1] + ("old",)}):
            self.assertEqual(paths(1), [((middle, "20?"),)])
        db.execute("UPDATE file_hashes SET sha256 = '' WHERE rel_path = ?", (str(middle),))
        self.assertEqual(paths(4), [])
        self.assertIn(f"stale: {middle}", warnings)
        db.execute("UPDATE file_hashes SET sha256 = ''")
        with self.assertRaisesRegex(ValueError, "Refresh"):
            paths(4)


if __name__ == "__main__":
    unittest.main()
