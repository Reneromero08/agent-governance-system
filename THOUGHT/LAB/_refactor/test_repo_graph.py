"""Offline tests. No source files, checkouts or Git state are created."""
import ast
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import repo_graph as rg
else:
    import repo_graph as rg


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.source = rg.CAT / "example/caller.py"
        self.target = self.source.with_name("helper.py")
        self.other = rg.LAB / "other/helper.py"
        self.graph = rg.Graph(self.db, {self.source, self.target, self.other})

    def rows(self, table="edges"):
        return self.db.execute("SELECT * FROM " + table).fetchall()

    def test_compass_pins_and_theorem_use_the_same_physical_file(self):
        old = rg.connections.COMPASS / "active_inquiry/Inquiry.lean"
        proof = rg.connections.COMPASS / "studies/inquiry/active_inquiry/Inquiry.lean"
        owner = proof.with_name("inquiry_span.mechanism.json")
        manifest = rg.REPLAY_DIR / "example.json"
        with sqlite3.connect(":memory:") as db:
            self.addCleanup(db.close)
            graph = rg.Graph(db, {owner, proof, manifest})
            graph.records(owner, (rg.ROOT / owner).read_text())
            self.assertIn((str(proof), "cites_theorem", "Inquiry.span"),
                          db.execute("SELECT dst,kind,detail FROM edges").fetchall())
            record = dict.fromkeys(rg.REPLAY_GROUPS, {})
            record["support"] = {str(old.relative_to(rg.LAB)): rg.digest(proof)}
            graph.records(manifest, json.dumps(dict(record, schema="lab.replay.v1")))
            db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(proof), rg.digest(proof)))
            graph.link_pins()
            self.assertEqual(db.execute("SELECT dst FROM edges WHERE kind='replay_pin'").fetchall(),
                             [(str(proof),)])
            with self.assertRaisesRegex(ValueError, "Ambiguous Compass"):
                rg.Graph(db, {proof, old}, resume=True)

    def test_search_path_can_override_same_named_sibling(self):
        self.graph.code(self.source, b"""
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "other"))
from helper import value
""")
        self.assertEqual(self.rows(), [(str(self.source), str(self.other), "imports", "inferred", 3, "")])

    def test_hash_references_wait_for_all_files_and_keep_the_field(self):
        record = self.source.with_suffix(".json")
        sha = "ab" * 32
        self.graph.records(record, json.dumps({"a/b~": [sha.upper(), sha], "other": "f" * 64}))
        self.assertEqual(self.rows(), [])
        self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(self.target), sha))
        self.graph.link_pins()
        self.assertEqual(self.rows(), [(str(record), str(self.target), "hash_ref", "sha256", 0, "/a~1b~0/0")])

    def test_ambiguous_hashes_keys_and_substrings_are_not_edges(self):
        record = self.source.with_suffix(".json")
        sha = "a" * 64
        for p in (self.target, self.other):
            self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(p), sha))
        self.graph.records(record, json.dumps({sha: "not a hash", "text": "prefix" + sha, "duplicate": sha}))
        self.graph.link_pins()
        self.assertEqual(self.rows(), [])
        self.assertEqual(self.rows("gaps"), [(str(record), 0, "ambiguous file hash", "/duplicate")])

    def test_same_bytes_keep_distinct_named_inputs_and_unresolved_bare_hash(self):
        record = self.source.with_suffix(".json")
        sha = "ab" * 32
        for name in ("helper.py", "a~b/tool.c", "receipt.json", "run.tsv", "unnamed.py"):
            self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(record.parent / name), sha))
        self.graph.records(record, json.dumps({
            "checksum": sha,
            "sources": {"helper.py": sha.upper()},
            "files": {"a~b/tool.c": {"sha256": sha}, "helper.py": sha},
            "artifact_sha256": {"receipt.json": sha},
            "source_hashes": {"run.tsv": sha},
        }))
        self.graph.link_pins()
        self.assertCountEqual(self.rows(), [
            (str(record), str(record.parent / name), "hash_ref", "sha256", 0, pointer)
            for name, pointer in [("helper.py", "/sources/helper.py"),
                                  ("a~b/tool.c", "/files/a~0b~1tool.c/sha256"),
                                  ("receipt.json", "/artifact_sha256/receipt.json"),
                                  ("run.tsv", "/source_hashes/run.tsv")]])
        self.assertEqual(self.rows("gaps"), [(str(record), 0, "ambiguous file hash", "/checksum")])

    def test_duplicate_digest_never_guesses_a_file_or_follows_traversal(self):
        record = self.source.with_suffix(".json")
        sha = "ab" * 32
        for p in (self.target, self.other):
            self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(p), sha))
        self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(record.parent / "old.py"), "a" * 64))
        self.graph.records(record, json.dumps({
            "sources": {key: sha for key in ("old.py", "missing.py", "./helper.py", "sub/../helper.py",
                                             "/helper.py", r"sub\helper.py", str(self.other))},
            "unrecognized": {"helper.py": sha},
            "files": {"helper.py": {"unrelated_sha256": sha}},
        }))
        self.graph.link_pins()
        self.assertEqual(self.rows(), [])
        self.assertEqual(len(self.rows("gaps")), 1)

    def test_schema_bound_alias_preserves_both_pointers_on_one_edge(self):
        src = self.source.with_name("FINAL_BINDINGS.json")
        dst = src.with_name("AUTHORITY_ARTIFACT.json")
        sha = "ab" * 32
        obj = dict(schema_id="CAT_CAS_PHASE6B6_GATE_A_FINAL_BINDINGS_V1",
                   authority_sha256=sha, artifact_sha256={dst.name: sha})
        self.assertFalse(list(rg.receipt_fields(src, dict(obj, schema_id="other"))))
        self.assertFalse(list(rg.receipt_fields(src, dict(obj, authority_sha256="cd" * 32))))
        self.graph.records(src, json.dumps(obj))
        for f in (src, dst, self.other):
            self.db.execute("INSERT INTO files(path,sha) VALUES(?,?)", (str(f), sha))
        self.graph.link_pins()
        self.assertEqual(self.rows("gaps"), [])
        self.assertEqual(len(self.rows()), 1)
        with patch.object(rg, "regular", return_value=True), patch.object(rg, "digest", return_value=sha):
            for start in (src, dst):
                line, = rg.trace(self.db, str(start), start == src, 1, ["hash_ref"], 3)
                self.assertIn("/artifact_sha256/AUTHORITY_ARTIFACT.json, /authority_sha256", line)

    def test_inventory_requires_exact_safe_path_size_and_hash(self):
        src = self.source.with_name("EVIDENCE_INVENTORY.json")
        sha = "ab" * 32
        for schema, (group, key, length) in rg.INVENTORIES.items():
            row = {key: "logs/empty.txt", length: 0, "sha256": sha}
            obj = {"schema_id": schema, group: [row], "file_count": 1}
            self.assertEqual(list(rg.receipt_fields(src, obj)), [("logs/empty.txt", 0, (f"/{group}/0/sha256",))])
            for name in ("../empty", "/empty", "a//b", "./empty", "D:/log", r"logs\empty", src.name):
                with self.assertRaises(ValueError):
                    list(rg.receipt_fields(src, {**obj, group: [{**row, key: name}]}))
            with self.assertRaises(ValueError):
                list(rg.receipt_fields(src, {**obj, group: [row, row], "file_count": 2}))
        self.db.execute("INSERT INTO files(path,sha,bytes) VALUES(?,?,0)", (str(self.other), sha))
        self.graph.records(src, json.dumps(obj))
        self.graph.link_pins()
        self.assertFalse(self.rows())  # No fallback to the only surviving copy.
        self.assertEqual(self.rows("gaps")[0][2], "receipt input drift")

    def test_file_loads_and_unresolved_paths(self):
        self.graph.code(self.source, b"""
HERE = Path(__file__).resolve().parent
spec_from_file_location("a", str(HERE / "helper.py"))
spec_from_file_location("b", "THOUGHT/LAB/other/helper.py")
spec_from_file_location("c", os.path.join(os.path.dirname(__file__), "helper.py"))
spec_from_file_location("d", arbitrary())
runpy.run_path(HERE / "absent.py")
""")
        self.assertCountEqual([r[1] for r in self.rows()], [str(self.target)] * 2 + [str(self.other)])
        self.assertEqual([r[2] for r in self.rows("gaps")], ["computed loader", "loader path absent"])

    def test_parent_search_and_no_basename_fallback(self):
        tree = ast.parse("""
BASE = next(d for d in Path(__file__).resolve().parents if d.name == "CAT_CAS")
p = BASE / "old" / "helper.py"
module = importlib.util.spec_from_file_location("x", p)
""")
        self.assertEqual(list(rg.impact.file_loads(tree, self.source)), [(rg.CAT / "old/helper.py", 4)])
        self.assertIsNone(rg.relative(self.source, "old/helper.py", self.graph.paths))

    def test_function_local_loads_and_non_loader_names(self):
        self.graph.code(self.source, b"""
path = Path(__file__).with_name("helper.py")
def run_path(exact, student):
    return exact
def load():
    path = Path(__file__).resolve().with_name("helper.py")
    spec_from_file_location("h", str(path))
    run_path("unrelated.py", 3)
def other(path):
    runpy.run_path(path)
def ambiguous(flag):
    path = Path(__file__).with_name("helper.py")
    if flag:
        path = get_external()
    runpy.run_path(path)
def invalid():
    runpy.run_path(Path(__file__).with_name("../helper.py"))
""")
        self.assertEqual([(r[1], r[2]) for r in self.rows()], [(str(self.target), "loads")])
        self.assertCountEqual([(r[1], r[2]) for r in self.rows("gaps")],
                              [(10, "computed loader"), (15, "computed loader"), (17, "computed loader")])

    def test_links_and_archive_records_keep_separate_meanings(self):
        report = self.source.with_suffix(".md")
        self.graph.references(report, "[helper](helper.py)\npython3 -B helper.py\n")
        ledger = rg.LAB / "_archive/receipt.sha256"
        self.graph.references(ledger, "a" * 64 + "  THOUGHT/LAB/missing.bmp")
        self.assertCountEqual([r[2:4] for r in self.rows()],
                              [("links", "explicit"), ("reproduces", "inferred"), ("archived", "recorded")])
        self.graph.add(report, rg.PROTECTED, "mentions", "inferred")
        self.assertEqual(len(self.rows()), 3)
        self.assertIsNone(rg.relative(Path("README.md"), "AGENTS.md", {rg.LAB / "AGENTS.md"}))

    def test_tracked_snapshot_ignores_only_untracked_changes(self):
        self.db.execute("INSERT INTO meta VALUES('tracked_only','1')")
        self.db.execute("INSERT INTO files VALUES(?, 'today', 1, 1, 0)", (str(self.target),))
        with patch.object(rg, "tracked_inventory", return_value=({self.source, self.target}, {})) as tracked, \
             patch.object(rg, "inventory") as inventory, patch.object(rg, "regular", return_value=True), \
             patch.object(rg, "digest", return_value="changed"):
            self.assertCountEqual(list(rg.changes(self.db)), [self.source, self.target])
            tracked.assert_called_once_with()
            inventory.assert_not_called()

    def test_queries_filter_and_reject_changed_intermediates(self):
        for p in self.graph.paths:
            self.db.execute("INSERT INTO files VALUES(?, 'today', 1, 1, 0)", (str(p),))
        self.graph.add(self.source, self.target, "loads", "explicit", 4)
        self.graph.add(self.target, self.other, "imports", "inferred", 2)
        self.graph.add(self.other, self.source, "mentions", "inferred", 1)
        def trace(kinds=None):
            return list(rg.trace(self.db, str(self.other), False, 3, kinds, 5, str(self.source)))
        with patch.object(rg, "regular", return_value=True), patch.object(rg, "digest", return_value="today"):
            self.assertEqual(trace(["loads"]), [])
            self.assertEqual(len(trace()), 1)
            self.assertIn("loads/explicit L4", trace()[0])
            self.db.execute("UPDATE files SET sha='old' WHERE path=?", (str(self.target),))
            with self.assertRaisesRegex(ValueError, "Stale"):
                trace()

    def test_library_bases_are_scoped_and_symbol_specific(self):
        tree = ast.parse("""import torch.nn as nn
import pytest
import project as local
from torch.nn import Module as Base
class Real(local.Module): pass
class External(nn.Module, local.Mixin): pass
class Direct(Base): pass
def check():
    torch = pytest.importorskip('torch')
    layers = torch.nn
    for i in range(2):
        class Nested(layers.Module): pass
def factory(nn):
    class Own(nn.Module): pass
class Both(nn.Module, local.Module): pass
from . import nn
class Sibling(nn.Module): pass
""")
        self.assertEqual(rg.impact.external_bases(tree, {"project"}), {
            (6, "External", "Module"), (7, "Direct", "Module"), (12, "Nested", "Module"),
        })

    def test_cross_repository_calls_require_both_endpoint_hashes(self):
        cbm = sqlite3.connect(":memory:")
        self.addCleanup(cbm.close)
        cbm.executescript("""
            CREATE TABLE projects(name,root_path);
            CREATE TABLE nodes(id,file_path,start_line,name);
            CREATE TABLE edges(project,source_id,target_id,type,properties);
            CREATE TABLE file_hashes(project,rel_path,sha256);
            INSERT INTO edges VALUES('ags',1,2,'CALLS','{"candidates":2}');
            INSERT INTO edges VALUES('ags',3,2,'CALLS','{}');
        """)
        cbm.execute("INSERT INTO projects VALUES('ags',?)", (str(rg.ROOT),))
        for i, p in enumerate([self.source, self.target, self.other], 1):
            cbm.execute("INSERT INTO nodes(id,file_path) VALUES(?,?)", (i, str(p)))
            cbm.execute("INSERT INTO file_hashes VALUES('ags',?,?)", (str(p), "old" if i == 3 else "today"))
            self.db.execute("INSERT INTO files VALUES(?, 'today', 1, 1, 0)", (str(p),))
        self.graph.memory(cbm)
        self.assertEqual(self.rows(), [(str(self.source), str(self.target), "calls", "ambiguous", 0, "1")])

        # A good call between the same two files must not promote a bad
        # symbol match. TESTS has no candidates field, and can arrive first.
        self.db.execute("DELETE FROM edges")
        for i, p in enumerate((self.target, Path("pytest.ini"), Path("suffix.py"), Path("orphan.py"),
                               Path("book.py"), Path("deploy.rs"), Path("helper.rs")), 4):
            cbm.execute("INSERT INTO nodes(id,file_path) VALUES(?,?)", (i, str(p)))
            cbm.execute("INSERT INTO file_hashes VALUES('ags',?,?)", (str(p), "today"))
            self.db.execute("INSERT OR IGNORE INTO files VALUES(?, 'today', 1, 1, 0)", (str(p),))
        cbm.executescript("""
            INSERT INTO edges VALUES('ags',1,2,'TESTS','{}'),('ags',1,4,'TESTS','{}'),
                ('ags',1,6,'TESTS','{}'),('ags',1,7,'TESTS','{}'),
                ('ags',1,4,'CALLS','{"strategy":"lsp_direct"}'),
                ('ags',1,6,'CALLS','{"strategy":"suffix_match","candidates":1}'),
                ('ags',1,8,'CALLS','{"strategy":"unique_name","candidates":1,"callee":"open"}'),
                ('ags',1,8,'TESTS','{}'),
                ('ags',9,2,'IMPORTS','{"local_name":"HashSet"}'),
                ('ags',9,2,'REFERENCES_FILE','{}'),
                ('ags',9,10,'IMPORTS','{}'),
                ('ags',1,5,'IMPORTS','{"local_name":"pytest"}'),('ags',1,5,'REFERENCES_FILE','{}'),
                ('ags',1,4,'IMPORTS','{}');
        """)
        for i, p in enumerate(("native.h", "tape.c", "shim.inc", "driver.cpp"), 11):
            cbm.execute("INSERT INTO nodes(id,file_path) VALUES(?,?)", (i, p))
            cbm.execute("INSERT INTO file_hashes VALUES('ags',?,?)", (p, "today"))
            self.db.execute("INSERT INTO files VALUES(?, 'today', 1, 1, 0)", (p,))
            cbm.execute("INSERT INTO edges VALUES('ags',?,2,'IMPORTS','{}')", (i,))
        cbm.executescript("""
            INSERT INTO edges VALUES('ags',12,11,'IMPORTS','{}'), ('ags',12,2,'REFERENCES_FILE','{}');
        """)
        self.graph.memory(cbm)
        native = {(src, dst, kind) for src, dst, kind, *_ in self.rows()
                  if src.endswith((".c", ".h", ".inc", ".cpp"))}
        self.assertEqual(native, {("tape.c", "native.h", "imports"),
                                  ("tape.c", str(self.target), "references_file")})
        labels = {(dst, kind, basis) for _, dst, kind, basis, _, _ in self.rows()}
        self.assertIn(("book.py", "calls", "ambiguous"), labels)
        self.assertIn(("book.py", "tests", "ambiguous"), labels)
        rust = {(dst, kind) for src, dst, kind, *_ in self.rows() if src == "deploy.rs"}
        self.assertEqual(rust, {(str(self.target), "references_file"), ("helper.rs", "imports")})
        self.assertNotIn(("pytest.ini", "imports", "indexed"), labels)
        self.assertIn(("pytest.ini", "references_file", "indexed"), labels)
        self.assertIn((str(self.target), "imports", "indexed"), labels)
        for basis in ("indexed", "ambiguous"):
            self.assertIn((str(self.target), "tests", basis), labels)
        self.assertIn(("suffix.py", "calls", "ambiguous"), labels)
        self.assertIn(("suffix.py", "tests", "ambiguous"), labels)
        self.assertIn(("orphan.py", "tests", "ambiguous"), labels)
        cbm.execute("UPDATE nodes SET name='open' WHERE id=8")
        self.db.execute("DELETE FROM edges")
        with patch.object(rg.impact, "builtin_collision", return_value=True):
            self.graph.memory(cbm)
        self.assertFalse([row for row in self.rows() if row[1] == "book.py"])
        cbm.execute("INSERT INTO edges VALUES('ags',1,8,'CALLS','{}')")
        with patch.object(rg.impact, "builtin_collision", return_value=True):
            self.graph.memory(cbm)
        self.assertEqual({row[2:4] for row in self.rows() if row[1] == "book.py"},
                         {("calls", "indexed"), ("tests", "indexed")})
        cbm.execute("DELETE FROM edges WHERE target_id=8 AND type='CALLS' AND properties='{}'")
        self.db.execute("DELETE FROM edges")
        cbm.executescript("""
            UPDATE nodes SET name='Child', start_line=3 WHERE id=1;
            UPDATE nodes SET name='Module' WHERE id=2;
            UPDATE nodes SET name='Mixin' WHERE id=4;
            INSERT INTO edges VALUES('ags',1,2,'INHERITS','{}'),('ags',1,4,'INHERITS','{}');
        """)
        with patch.object(self.graph, "_external_bases", return_value={(3, "Child", "Module")}):
            self.graph.memory(cbm)
        inherited = [r for r in self.rows() if r[2] == "inherits"]
        self.assertEqual(inherited, [(str(self.source), str(self.target), "inherits", "indexed", 0, "1")])
        with patch.object(rg, "regular", return_value=True), patch.object(rg, "digest", return_value="today"):
            self.assertFalse(list(rg.trace(self.db, "book.py", False, 1, ["calls"], 10)))
            self.assertEqual(len(list(rg.trace(self.db, "book.py", False, 1, ["calls"], 10,
                                               include_ambiguous=True))), 1)
            rows = list(rg.trace(self.db, str(self.source), True, 1, ["tests"], 10, include_ambiguous=False))
            self.assertEqual(rows, [f"{self.source} -[tests/indexed]-> {self.target}"])


if __name__ == "__main__":
    unittest.main()
