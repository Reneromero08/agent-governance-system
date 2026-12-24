"""Check all registered moves offline using the actual ledgers and tracked paths."""
import ast
import json
import os
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

if __package__:
    from . import ags_graph as cli
else:
    import ags_graph as cli

from _lib import env_paths
from CAT_CAS._lib import paths as cat_paths

graph = cli.graph
LAB_MOVES = graph.LAB / "_refactor/path_aliases.json"
CAT_MOVES = graph.CAT / "control/path_aliases.json"
SCHEDULES = graph.CAT / "_lib/family10h_schedule_aliases.json"


class RegisteredMoves(unittest.TestCase):
    def test_agent_bootstraps_point_to_lab(self):
        # Inspect the literals without importing agents that can start jobs.
        lab = graph.ROOT / graph.LAB
        paths = graph.git("ls-files", "-z", "--", str(graph.LAB / "AGENTS"),
                          str(graph.LAB / "ORACLE")).decode().split("\0")
        checked = set()
        for name in paths:
            path = graph.ROOT / name
            if path.suffix != ".py" or {"_archive", "archive", "evidence"}.intersection(path.parts):
                continue
            source = path.read_bytes()
            if b"_LAB_ROOT = Path(__file__).resolve().parents[" not in source:
                continue
            with self.subTest(path=name):
                for node in ast.parse(source).body:
                    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "_LAB_ROOT":
                        self.assertEqual(path.parents[ast.literal_eval(node.value.slice)], lab)
                        checked.add(path.relative_to(lab).parts[0])
                if "turbo_swarm" in path.parts:
                    self.assertNotIn(b' / "TURBO_SWARM"', source)
        self.assertEqual(checked, {"AGENTS", "ORACLE"})

    def test_roots_ignore_empty_lab_marker(self):
        lab = graph.ROOT / graph.LAB
        self.assertEqual(cat_paths.repo_root(), graph.ROOT)
        self.assertEqual(env_paths.repo_root(), graph.ROOT)
        self.assertEqual(cat_paths.eigen_buddy_rust(),
                         lab / "EIGEN_HOLO/eigen_buddy/core/rust_ffi/target/release")
        for marker in (graph.ROOT / ".git/HEAD", graph.ROOT / ".git"):
            with patch.object(Path, "is_file", lambda p: p == marker), \
                 patch.object(Path, "exists", lambda p: p in (lab / ".git", graph.ROOT / ".git")):
                self.assertEqual(cat_paths.repo_root(), graph.ROOT)
                self.assertEqual(env_paths.repo_root(), graph.ROOT)
        with patch.object(Path, "is_file", return_value=False), \
             patch.object(Path, "exists", return_value=True), self.assertRaises(RuntimeError):
            env_paths.repo_root()

    def test_all_routes(self):
        # Only the ledgers need digests for query_path. Include actual tracked
        # descendants so an empty directory cannot satisfy a graph lookup.
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("PRAGMA temp_store=MEMORY")
        db.execute("CREATE TABLE files(path TEXT PRIMARY KEY, sha TEXT)")
        tracked = graph.git("ls-files", "-z", "--", str(graph.LAB)).decode().split("\0")
        db.executemany("INSERT INTO files(path) VALUES(?)", ((p,) for p in tracked if p))
        tables = []
        for path in (LAB_MOVES, CAT_MOVES, SCHEDULES):
            db.execute("UPDATE files SET sha=? WHERE path=?", (graph.digest(path), str(path)))
            tables.append(json.loads((graph.ROOT / path).read_bytes()))
        lab, cat, schedules = tables

        for old, new in lab.items():
            with self.subTest(old=old):
                short = old.removeprefix("THOUGHT/LAB/").removeprefix("THOUGHT/DEPRECATED/")
                dest = graph.LAB / new.removeprefix("THOUGHT/LAB/")
                # Eigen Buddy now has live documents at both historical names.
                if short in ("EIGEN_HOLO/eigen_buddy/HANDOFF.md", "EIGEN_HOLO/eigen_buddy/ROADMAP.md"):
                    dest = graph.LAB / short
                self.assertTrue((graph.ROOT / dest).exists() and cli._indexed(db, dest))
                for name in {old, short, str(graph.LAB / short)}:
                    self.assertEqual(env_paths.resolve_path(name), graph.ROOT / dest)
                    self.assertEqual(cli.query_path(db, name), str(dest))
                self.assertEqual(env_paths.resolve_path(short, base=env_paths.lab_root()), graph.ROOT / dest)

        # Independently check the two documented second hops, including the
        # read-only schedule redirects. No experiment package needs importing.
        for old, new in [*cat.items(), *schedules.items()]:
            with self.subTest(old=old):
                dest = graph.CAT / schedules.get(new, cat.get(new, new))
                self.assertTrue((graph.ROOT / dest).exists() and cli._indexed(db, dest))
                for name in (old, "CAT_CAS/" + old, str(graph.CAT / old)):
                    self.assertEqual(cat_paths.resolve_path(name), graph.ROOT / dest, name)
                self.assertEqual(cli.query_path(db, "CAT_CAS/" + old), str(dest))

    def test_holo_retired_directories_point_to_inventories(self):
        retired = {
            "archives": ("eigen_layer_mapping.py", "holographic_text_generator.py"),
            "deprecated": ("_autotune.py", "superconducting_cavity.py"),
        }
        for prefix in ("", "THOUGHT/LAB/"):
            for group, names in retired.items():
                old = f"{prefix}EIGEN_HOLO/holo/{group}"
                with self.subTest(old=old):
                    index = env_paths.resolve_path(old + "/README.md", must_exist=True)
                    self.assertEqual(index, env_paths.lab_root() / "EIGEN_HOLO/holo"
                                     / "_archive" / group / "README.md")
                    inventory = index.read_text(encoding="utf-8")
                    for name in names:
                        self.assertIn(f"`{name}`", inventory)
                        self.assertFalse(env_paths.resolve_path(f"{old}/{name}").exists())

    def test_shared_reader_is_also_visible_to_dependency_scans(self):
        self.assertIs(cat_paths.PathAliases, env_paths.PathAliases)
        reader = graph.CAT / "_lib/paths.py"
        shared = graph.LAB / "_lib/env_paths.py"
        resolver = graph.impact.ScriptImports({reader, shared}, graph.ROOT)
        tree = ast.parse((graph.ROOT / reader).read_bytes())
        self.assertIn(shared, {dst for dst, _, _ in resolver.targets(reader, tree)})

    def test_cat_reader_spellings_and_precedence(self):
        cc = cat_paths.cat_cas_root()
        current = cc / "control/lessons"
        for name in (r"CAT_CAS\docs\REPORTS\POLICIES", "./CAT_CAS/docs/REPORTS/POLICIES",
                     cc / "docs/REPORTS/POLICIES", "CAT_CAS/control/lessons"):
            self.assertEqual(cat_paths.resolve_path(name), current)
        for name in ("CAT_CASX/docs/REPORTS/POLICIES", "CAT_CAS/docs/REPORTS/POLICIES2",
                     ".docs/REPORTS/POLICIES", "../docs/REPORTS/POLICIES"):
            self.assertEqual(cat_paths.resolve_path(name), graph.ROOT / name)
        moves = {str(i): str(i + 1) for i in range(6)}
        moves.update({"6": "control", "control": "wrong", "a": "b", "b": "a"})
        with patch.object(cat_paths, "_ALIAS_CACHE", env_paths.PathAliases(moves)):
            self.assertEqual(cat_paths.resolve_path("CAT_CAS/0/lessons"), current)
            self.assertEqual(cat_paths.resolve_path("CAT_CAS/a"), graph.ROOT / "CAT_CAS/a")
            self.assertEqual(cat_paths.resolve_path("CAT_CAS/control/lessons"), current)

    def test_cat_reader_respects_explicit_base(self):
        base = graph.ROOT / graph.LAB
        with patch.object(cat_paths, "_ALIAS_CACHE", env_paths.PathAliases({"current": "LAB_INDEX.md"})):
            self.assertEqual(cat_paths.resolve_path("current", base), base / "LAB_INDEX.md")
            self.assertEqual(cat_paths.resolve_path("current/missing", base), base / "current/missing")

    def test_missing_inputs_and_writer_destinations(self):
        lab = env_paths.lab_root()
        db = "data/db/feral_eternal.db"
        for prefix in ("", "./", "THOUGHT/LAB/"):
            self.assertEqual(env_paths.resolve_path(prefix + "FERAL_RESIDENT/" + db),
                             lab / "AGENTS/feral_resident" / db)
        self.assertEqual(env_paths.resolve_path(r"EIGEN_ALIGNMENT\lib\handshake.py"),
                         lab / "EIGEN_HOLO/eigen_buddy/_lib/alignment/handshake.py")
        self.assertEqual(env_paths.resolve_path("CAT_CHAT/compass_agi"),
                         lab / "AGENTS/market_bot/compass_agi")
        for name in ("CAT_CHATTER/file", ".hidden/file"):
            self.assertEqual(env_paths.resolve_path(name), graph.ROOT / name)
        self.assertEqual(env_paths.resolve_path(lab / "CAT_CHAT"), lab / "CAT_CHAT")
        base = lab / "_refactor"
        self.assertEqual(env_paths.resolve_path("FERAL_RESIDENT/output", base=base),
                         base / "AGENTS/feral_resident/output")
        self.assertEqual(env_paths.resolve_path("THOUGHT/LAB/FERAL_RESIDENT/output", base=lab),
                         lab / "AGENTS/feral_resident/output")
        for logical in json.loads((graph.ROOT / SCHEDULES).read_bytes()):
            # Only readers should ever receive a shared TSV.
            self.assertEqual(env_paths.resolve_path(graph.CAT / logical), graph.ROOT / graph.CAT / logical)

    @unittest.skipIf(os.name == "nt", "POSIX recovery of Windows absolute legacy inputs")
    def test_windows_absolute_legacy_inputs_on_posix(self):
        cc = cat_paths.cat_cas_root()
        rr = cat_paths.repo_root()
        expected = cat_paths.resolve_path("7_decoder/49_the_decoder", base=cc)
        self.assertTrue(expected.exists())

        for name in (
            "D:/old-checkout/THOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder",
            r"D:\old-checkout\THOUGHT\LAB\CAT_CAS\7_decoder\49_the_decoder",
            r"\\fileserver\share\old\THOUGHT\LAB\CAT_CAS\7_decoder\49_the_decoder",
            "D:/THOUGHT/LAB/CAT_CAS/_lib/paths.py",
        ):
            with self.subTest(path=name):
                resolved = cat_paths.resolve_path(name)
                target = cc / "_lib/paths.py" if name.endswith("paths.py") else expected
                self.assertEqual(resolved, target)

        for name in (
            "Z:/models/weights",
            "D:relative/THOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder",
            "D:/old/THOUGHT/LAB/CAT_CAS_OLD/7_decoder/49_the_decoder",
            "D:/old/XTHOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder",
            "D:/old/THOUGHT/LAB/CAT_CAS",
            "D:/old/THOUGHT/LAB/CAT_CAS/../_lib/paths.py",
            "D:/old/C:/THOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder",
            "D:/old/THOUGHT/LAB/CAT_CAS/E:/7_decoder/49_the_decoder",
        ):
            with self.subTest(path=name):
                raw = Path(name.replace("\\", "/"))
                self.assertEqual(cat_paths.resolve_path(name), rr / raw)
                self.assertNotEqual(cat_paths.resolve_path(name), expected)

        missing = "D:/old/THOUGHT/LAB/CAT_CAS/_lib/missing_absent_file.py"
        self.assertEqual(cat_paths.resolve_path(missing), rr / Path(missing))
        explicit_base = Path("/explicit-base")
        windows_path = "D:/THOUGHT/LAB/CAT_CAS/_lib/paths.py"
        with patch.object(Path, "exists", return_value=True):
            self.assertEqual(cat_paths.resolve_path(windows_path, base=explicit_base),
                             explicit_base / windows_path)

        native = cc / "_lib/paths.py"
        self.assertEqual(cat_paths.resolve_path(native), native)
        self.assertEqual(cat_paths.resolve_path("7_decoder/49_the_decoder", base=cc), expected)
        legacy_native = Path("/old/checkout/THOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder")
        self.assertEqual(cat_paths.resolve_path(legacy_native), expected)
        lookalike_native = Path("/old/XTHOUGHT/LAB/CAT_CAS/7_decoder/49_the_decoder")
        self.assertEqual(cat_paths.resolve_path(lookalike_native), lookalike_native)

    def test_bad_moves_cannot_redirect_writes(self):
        table = cli.PathAliases({"a": "b", "b": "a", "escape": "../other", "drive": "D:/other",
                                "abs": "/other", "same": "one", "THOUGHT/LAB/same": "two",
                                "expand": "expand/nested", "nested": "a", "nested/sub": "win"})
        for key in ("a", "escape", "drive", "abs", "same", "expand/file", "nested/../out"):
            self.assertIsNone(table.resolve(Path(key), lambda p: False, allow_missing=True))
        self.assertEqual(table.resolve(Path("nested/sub/new"), lambda p: False, allow_missing=True),
                         Path("win/new"))
        self.assertIsNone(table.resolve(Path("nested/sub/new"), lambda p: False))
