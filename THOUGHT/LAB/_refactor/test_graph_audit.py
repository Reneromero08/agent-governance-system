"""No experiments run and no filesystem changes for graph review fixtures."""
import hashlib
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch, Mock

from _refactor import graph_audit as audit


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript(audit.graph.SCHEMA + "CREATE TABLE pins(path,sha,ptr);")
        self.data = {str(audit.LOADERS.relative_to(audit.graph.ROOT)): b"[]"}
        for change in (
            patch.object(audit.graph, "regular", lambda p: str(p) in self.data),
            patch.object(audit.graph, "digest", lambda p: hashlib.sha256(self.data[str(p)]).hexdigest()),
            patch.object(Path, "read_bytes", lambda p: self.data[str(p.relative_to(audit.graph.ROOT))]),
        ):
            change.start()
            self.addCleanup(change.stop)

    def file(self, name, data):
        self.data[name] = data
        sha = hashlib.sha256(data).hexdigest()
        self.db.execute("INSERT OR REPLACE INTO files VALUES(?,?,?,1,0)", (name, sha, len(data)))
        return sha

    def test_member_is_local_unique_and_hash_checked(self):
        src = audit.LAB + "run/COPYBACK_MANIFEST.json"
        dst = audit.LAB + "run/log"
        sha = self.file(dst, b"data")
        self.file(audit.LAB + "other/log", b"data")
        ptr = "/entries/0/sha256"
        self.db.execute("INSERT INTO gaps VALUES(?,0,'ambiguous file hash',?)", (src, ptr))
        self.db.execute("INSERT INTO pins VALUES(?,?,?)", (src, sha, ptr))
        entry = dict(path="log", size=4, sha256=sha)

        def resolve(rows, schema="ORBITSTATE_COPYBACK_MANIFEST_V2"):
            self.file(src, json.dumps(dict(schema=schema, entries=rows)).encode())
            return list(audit.hashes(self.db))[0].get("dst")

        self.assertIsNone(resolve([entry], "unknown"))
        self.assertIsNone(resolve([entry, entry]))
        for change in (dict(size=True), dict(size=3), dict(path="../other/log"), dict(sha256="0"*64)):
            self.assertIsNone(resolve([dict(entry, **change)]))
        self.assertEqual(resolve([entry]), dst)
        self.data[dst] = b"fake"
        self.assertIsNone(resolve([entry]))
        self.data[dst] = b"data"
        audit.decorate(self.db, "hash_ref")
        self.assertEqual(list(self.db.execute("SELECT dst,detail FROM edges")), [(dst, ptr)])
        self.assertFalse(list(self.db.execute("SELECT * FROM main.edges")))
        with self.assertRaises(sqlite3.OperationalError):
            self.db.execute("INSERT INTO meta VALUES('name','value')")

    def test_no_false_project_imports_or_stale_suppression(self):
        dst = audit.LAB + "B.lean"
        self.file(dst, b"theorem h : True := by trivial")
        for i, data in enumerate((b"", b"import Std\n", b"import Std\nimport A", b"import A", b"import Std Other")):
            src = audit.LAB + str(i) + ".lean"
            self.file(src, data)
            for basis in ("ambiguous", "indexed"):
                self.db.execute("INSERT INTO edges VALUES(?,?,'calls',?,1,'h')", (src, dst, basis))
        self.data[audit.LAB + "0.lean"] = b"import External"
        audit.decorate(self.db, "calls", True)
        self.assertEqual(self.db.execute("SELECT count(*) FROM main.edges").fetchone(), (10,))
        self.assertEqual(self.db.execute("SELECT count(*) FROM edges").fetchone(), (9,))
        self.assertEqual(list(self.db.execute("SELECT basis FROM edges WHERE src=?", (audit.LAB+"1.lean",))),
                         [("indexed",)])

    def test_loader_requires_exact_caller_line_and_target(self):
        src, dst = audit.LAB + "A.py", audit.LAB + "B.py"
        caller = self.file(src, b"loader")
        target = self.file(dst, b"module")
        self.db.execute("INSERT INTO gaps VALUES(?,1,'computed loader','')", (src,))
        entry = dict(file="A.py", sha256=caller, line=1, targets=["B.py"])

        def targets(**change):
            registry = Mock()
            registry.read_bytes.return_value = json.dumps([dict(entry, **change)]).encode()
            return list(audit.sites(self.db, registry))[0]["targets"]

        self.assertEqual(targets(pins={"B.py": target}), [dst])
        self.assertFalse(targets(pins={"B.py": None}))
        self.assertFalse(targets(targets=["B.py", "C.py"], pins={"B.py": target}))
        self.assertFalse(targets(targets=["B.py", "C.py"]))
        self.assertFalse(targets(targets=["B.py", "C.py"], pins={"B.py": target, "C.py": target}))
        binding = self.file(audit.LAB + "provider.py", b"source path")
        self.assertEqual(targets(bindings={"provider.py": binding}), [dst])
        self.assertFalse(targets(bindings={"provider.py": caller}))
        self.assertFalse(targets(bindings={"missing.py": binding}))
        self.data[audit.LAB + "provider.py"] = b"changed"
        self.assertFalse(targets(bindings={"provider.py": binding}))
        with self.assertRaises(ValueError):
            targets(bindings={"../escape.py": binding})
        self.assertFalse(targets(pins={"B.py": caller}))
        self.assertFalse(targets(sha256="0"*64))
        self.assertFalse(targets(line=2))
        with self.assertRaises(ValueError):
            targets(targets=["../B.py"])
        self.data[dst] = b"modified"
        self.assertFalse(targets())
        self.data[dst] = b"module"
        self.data[src] = b"modified"
        self.assertFalse(targets())

    def test_relative_loader_needs_exact_launcher_literal_and_sibling(self):
        src = audit.LAB + "run/A.py"
        caller = self.file(src, b"run")
        dest = self.file(audit.LAB + "run/B.py", b"target")
        launch = self.file(audit.LAB + "run/run.sh", b"cd run")
        self.db.execute("INSERT INTO gaps VALUES(?,1,'loader path absent','B.py')", (src,))
        entry = dict(file="run/A.py", line=1, sha256=caller, literal="B.py",
                     targets=["run/B.py"], pins={"run/B.py": dest}, bindings={"run/run.sh": launch})

        def targets(**change):
            registry = Mock()
            registry.read_bytes.return_value = json.dumps([dict(entry, **change)]).encode()
            return list(audit.sites(self.db, registry))[0]["targets"]

        self.assertEqual(targets(), [audit.LAB + "run/B.py"])
        for change in (dict(literal="C.py"), dict(bindings={}), dict(pins={}),
                       dict(targets=["B.py"]), dict(bindings={"run/run.sh": dest})):
            self.assertFalse(targets(**change))
        self.data[audit.LAB + "run/run.sh"] = b"changed"
        self.assertFalse(targets())

    def test_catos_only_uses_first_twenty_in_sorted_order(self):
        base = audit.graph.ROOT / audit.LAB
        folder = base / "CAT_CAS/active/c_wall_2_multitape/moonshot_core/candidates"
        paths = [folder / f"cand_{i:02}.py" for i in range(21)]
        entry = dict(file=audit.CATOS_COHORT, targets=[str(p.relative_to(base)) for p in paths[:20]])
        with patch.object(Path, "glob", return_value=paths[::-1]):
            self.assertTrue(audit.selection_matches(entry))
        with patch.object(Path, "glob", return_value=[folder / "cand_0.py", *paths]):
            self.assertFalse(audit.selection_matches(entry))

    def test_packet_entry_count_is_absent_or_exact_int(self):
        sha = "a" * 64
        ptr = "/entries/0/sha256"
        entry = dict(path="log", size=4, sha256=sha)

        def check(**overrides):
            obj = dict(schema="ORBITSTATE_COPYBACK_MANIFEST_V2", entries=[entry])
            obj.update(overrides)
            return audit.packet(json.dumps(obj).encode(), ptr, sha)

        expected = ("log", 4)
        self.assertEqual(check(), expected)
        self.assertEqual(check(entry_count=1), expected)
        for bad in (2, True, 1.0, None):
            with self.subTest(entry_count=bad):
                self.assertIsNone(check(entry_count=bad))
        for bad_rows in (entry, "log", None, ["log"]):
            with self.subTest(entries=bad_rows):
                self.assertIsNone(check(entries=bad_rows))

    def test_coverage_does_not_relocate_named_files(self):
        src = audit.LAB + "run/manifest.json"
        ptr = "/files/header.h/sha256"
        self.file(src, b"{}")
        sha = self.file(audit.LAB + "other/header.h", b"original")
        self.db.execute("INSERT INTO gaps VALUES(?,0,'ambiguous file hash',?)", (src, ptr))
        self.db.execute("INSERT INTO pins VALUES(?,?,?)", (src, sha, ptr))
        before = audit.review(self.db)
        self.assertEqual(before["hashes"][0]["status"], "named path outside tracked set")
        self.assertEqual(before["candidates"][sha], [audit.LAB + "other/header.h"])
        self.file(audit.LAB + "run/header.h", b"variant")
        after = audit.review(self.db)
        self.assertEqual(after["hashes"][0]["status"], "named path differs")
        self.assertNotIn("dst", after["hashes"][0])
        self.assertEqual(len(list(audit.display(after))), 3)

    def test_runtime_selection_requires_one_match(self):
        name = "CAT_CAS/active/entropy_hardening/eh06_demo.py"
        self.file(audit.LAB + name, b"demo")
        entry = dict(file="FORMALGEN/tests/test_formalgen_boundaries.py", targets=[name])
        path = audit.graph.ROOT / audit.LAB / name
        with patch.object(Path, "glob", return_value=[path]) as glob:
            self.assertTrue(audit.selection_matches(entry))
            glob.assert_called_once_with("eh06_*.py")
        with patch.object(Path, "glob", return_value=[path, path.with_name("eh06_extra.py")]):
            self.assertFalse(audit.selection_matches(entry))


class HistoricalLinks(unittest.TestCase):
    def test_reviewed_locations_and_destinations(self):
        rows = audit.HISTORICAL_LINKS.read_text().splitlines()
        self.assertGreaterEqual(len(rows), 100)
        for row in rows:
            source, number, old, target = row.split("\t")
            text = (audit.graph.ROOT / audit.LAB / source).read_text()
            self.assertIn(f"]({old})", text.splitlines()[int(number) - 1])
            self.assertTrue(audit.graph.regular(Path(audit.link_target(target))), target)

    def test_repo_scope_is_explicit(self):
        self.assertEqual(audit.link_target("LICENSE"), audit.LAB + "LICENSE")
        self.assertEqual(audit.link_target("@repo/LICENSE"), "LICENSE")
        for invalid in ("@repo/../LICENSE", "@repo//etc/passwd", "@repo/.git/config",
                        "@repo/", "@repo/AGENTS.md", "../LICENSE"):
            with self.assertRaises(ValueError):
                audit.link_target(invalid)

    def test_overlay_keeps_each_line_and_expires(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(audit.graph.SCHEMA)
        for path in ("paper.md", "new.md"):
            db.execute("INSERT INTO files VALUES(?,?,?,1,0)", (audit.LAB + path, "abc", 1))
        routes = "paper.md\t1\told.md\tnew.md\npaper.md\t2\told.md\tnew.md"
        with patch.object(Path, "read_text", return_value=routes), \
             patch.object(audit, "current", return_value=b"[a](old.md)\n[b](old.md)") as read, \
             patch.object(Path, "exists", return_value=False) as exists:
            self.assertEqual([r[4] for r in audit.historical_links(db)], [1, 2])
            exists.return_value = True
            self.assertFalse(list(audit.historical_links(db)))
            exists.return_value = False
            read.return_value = None
            self.assertFalse(list(audit.historical_links(db)))
            read.return_value = b"[moved](other.md)"
            self.assertFalse(list(audit.historical_links(db)))
