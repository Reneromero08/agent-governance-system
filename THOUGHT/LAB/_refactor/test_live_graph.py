"""Exercise live indexing in memory, without a checkout copy or background tasks."""
import hashlib
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import live_graph as live, ags_graph as cli, graph_search as engines
else:
    import live_graph as live
    import ags_graph as cli
    import graph_search as engines


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.source = Path("CAPABILITY/TOOLS/consumer.py")
        self.target = self.source.with_name("helper.py")
        self.data = {self.source: b"from helper import walsh\n", self.target: b"def walsh(): return 1\n"}
        self.old = {p: (1, 0, 0, 1, 1) for p in self.data}
        for mock in [
            patch.object(live.graph, "regular", side_effect=lambda p: p in self.data),
            patch.object(Path, "stat", return_value=SimpleNamespace(st_size=24)),
            patch.object(Path, "read_bytes", lambda path: self.data[path.relative_to(live.ROOT)]),
        ]:
            mock.start()
            self.addCleanup(mock.stop)
        live.index(self.db, ("abc", {}, self.old))
        self.paths = str(self.source), str(self.target)
        self.db.execute("UPDATE files SET cbm=1")
        self.db.execute("INSERT INTO edges VALUES(?,?,'calls','indexed',0,'1')", self.paths)

    def kinds(self):
        return {k for k, in self.db.execute("SELECT kind FROM edges WHERE src=? AND dst=?", self.paths)}

    def update(self, stamps):
        return live.index(self.db, ("def", {"pinned": "rev"}, stamps), self.old)

    def test_edit_removes_stale_calls_but_keeps_valid_import(self):
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.data[self.target] = b"def walsh(): return 3\n"
        self.assertEqual(self.update({**self.old, self.target: (1, 2, 0, 1, 1)}), 1)
        self.assertEqual(self.kinds(), {"imports"})
        self.assertEqual(dict(self.db.execute("SELECT path,cbm FROM files")),
                         {str(self.source): 1, str(self.target): 0})

    def test_tracking_change_retains_calls_and_content_generation(self):
        generation = live.generation(self.db)
        self.update({**self.old, self.target: (1, 0, 0, 1, 0)})
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.assertEqual(live.generation(self.db), generation)
        self.assertEqual(dict(self.db.execute("SELECT * FROM gitlinks")), {"pinned": "rev"})

    def test_removed_target_invalidates_consumer(self):
        self.update({self.source: self.old[self.source]})
        self.assertFalse(self.kinds())
        self.assertFalse(list(self.db.execute("SELECT * FROM signals WHERE path=?", (str(self.target),))))

    def test_script_arriving_after_protocol_resolves_reference(self):
        protocol = self.target.with_name("PROTOCOL.md")
        script = self.target.with_name("run_trial.py")
        self.data[protocol] = b"python3 run_trial.py\n"
        first = {**self.old, protocol: (1, 1, 1, 1, 1)}
        self.update(first)
        self.data[script] = b"print('trial')\n"
        live.index(self.db, ("ghi", {}, {**first, script: (1, 2, 2, 1, 0)}), first)
        self.assertEqual(self.db.execute("SELECT dst FROM edges WHERE src=? AND kind='reproduces'",
                                         (str(protocol),)).fetchone(), (str(script),))

    def test_qualified_module_added_after_consumer(self):
        src = Path("THOUGHT/LAB/EIGEN_HOLO/eigen_buddy/native_eigen.py")
        dst = Path("THOUGHT/LAB/_lib/native_eigen.py")
        wrong = Path("other/_lib/native_eigen.py")
        self.data[src] = b"from _lib.native_eigen import NativeEigen\n"
        self.data[wrong] = self.data[dst] = b"class NativeEigen: pass\n"
        first = {**self.old, src: (1, 1, 1, 1, 1)}
        self.update(first)
        sql = "SELECT dst FROM edges WHERE kind='imports' AND src=?"
        second = {**first, wrong: (1, 1, 1, 1, 1)}
        live.index(self.db, ("one", {}, second), first)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [])
        last = {**second, dst: (1, 1, 1, 1, 1)}
        live.index(self.db, ("two", {}, last), second)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [(str(dst),)])
        live.index(self.db, ("three", {}, second), last)
        self.assertEqual(self.db.execute(sql, (str(src),)).fetchall(), [])
        live.index(self.db, ("four", {}, self.old), second)
        self.assertFalse(self.db.execute("SELECT 1 FROM qualified_imports WHERE src=?",
                                         (str(src),)).fetchall())

    def test_unedited_hash_pin_expires_when_target_changes(self):
        sha = self.db.execute("SELECT sha FROM files WHERE path=?", (str(self.target),)).fetchone()[0]
        self.db.execute("INSERT INTO pins VALUES(?,?,?)", (str(self.source), sha, "/input"))
        self.update(self.old)
        self.assertIn("hash_ref", self.kinds())
        self.update(self.old)
        self.assertIn("hash_ref", self.kinds())
        self.data[self.target] = b"def walsh(): return 8\n"
        self.update({**self.old, self.target: (1, 2, 1, 1, 1)})
        self.assertNotIn("hash_ref", self.kinds())

    def test_draft_enters_changed_graph(self):
        new = Path("THOUGHT/LAB/CAT_CAS/demo/test_bridge.py")
        self.data[new] = b"def bridge(x): return x ^ 1\n"
        self.update({**self.old, new: (1, 0, 0, 1, 0)})
        self.assertEqual(self.db.execute("SELECT tracked FROM files WHERE path=?", (str(new),)).fetchone(), (0,))
        self.assertIn(("xor",), self.db.execute("SELECT name FROM signals WHERE path=?", (str(new),)).fetchall())

    def test_no_half_published_snapshot(self):
        with patch.object(live.graph, "regular", return_value=False):
            with self.assertRaisesRegex(ValueError, "Inventory changed"):
                self.update({**self.old, self.target: (1, 1, 0, 1, 1)})

    def test_failed_boundary_check_rolls_back_every_change(self):
        self.db.commit()
        generation = live.generation(self.db)
        with patch.object(live, "boundary", side_effect=ValueError("unmounted")):
            with self.assertRaisesRegex(ValueError, "unmounted"):
                live.write_snapshot(self.db, ("def", {}, {self.source: self.old[self.source]}),
                                    self.old, "", False)
        self.assertEqual(live.generation(self.db), generation)
        self.assertEqual(self.kinds(), {"imports", "calls"})
        self.assertFalse(self.db.in_transaction)

    def test_refresh_skips_unchanged_and_sees_new_head(self):
        self.db.commit()
        with patch.object(live, "boundary"), patch.object(live, "db_token", return_value=""), \
             patch.object(live, "inventory", return_value=("abc", {}, self.old)) as inventory:
            self.assertFalse(live.refresh(self.db))
            inventory.return_value = ("def", {}, self.old)
            self.assertTrue(live.refresh(self.db))
            self.assertEqual(dict(self.db.execute("SELECT * FROM meta"))["head"], "def")

    def add_guides(self, files):
        """Use the real index and digest checks with in-memory file contents."""
        self.data.update({Path(p): text.encode() for p, text in files.items()})
        self.update({p: (1, 0, 0, 1, 1) for p in self.data})
        for mock in [
            patch.object(Path, "read_text", lambda p: p.read_bytes().decode()),
            patch.object(live.graph, "digest", lambda p: hashlib.sha256(self.data[p]).hexdigest()),
            patch.object(engines, "sem_run", side_effect=AssertionError("unexpected semantic lookup")),
            patch.object(engines, "docs_run", side_effect=AssertionError("unexpected document lookup")),
        ]:
            mock.start()
            self.addCleanup(mock.stop)

    def test_formula_current_row_precedes_prior_evidence_even_during_refresh(self):
        base = "THOUGHT/LAB/FORMULA/"
        active = base + "active/v2_3/"
        index = active + "INDEX.md"
        prior = base + "baselines/v2_2/q34_platonic/VERDICT.md"
        verdict = active + "q07_multiscale/VERDICT.md"
        self.add_guides({
            index: "| Q34 | x | y | OPEN | - | 0 | - | 0 | q34_platonic |\n"
                   "| Q7 | topic | VERIFIED | 1 | 1 | 2 | 3 | q07_multiscale |\n",
            prior: "PARTIALLY_VERIFIED", verdict: "VERIFIED",
        })
        self.assertEqual(list(cli.search(self.db, "find", "Q34", 3)),
                         [index + ":1 \u00b7 Q34 OPEN", prior])
        self.assertEqual(list(cli.search(self.db, "docs", "formula q07", 2)),
                         [index + ":2 \u00b7 Q7 VERIFIED", verdict])
        self.data[Path(index)] = b"new verdict"
        self.assertIn("unavailable", next(cli.search(self.db, "find", "Q34", 1)))

    def test_most_specific_move_and_current_file_win(self):
        lab = "THOUGHT/LAB/"
        aliases = lab + "_refactor/path_aliases.json"
        current = lab + "OLD/keep.py"
        moved = lab + "OTHER/tool.py"
        self.add_guides({
            aliases: '{"OLD":"NEW","THOUGHT/DEPRECATED/OLD/sub":"THOUGHT/LAB/OTHER"}',
            current: "original", lab + "NEW/keep.py": "different", moved: "script",
        })
        self.assertEqual(list(cli.search(self.db, "find", r"OLD\sub\tool.py", 1)), [moved])
        self.assertEqual(list(cli.navigation(self.db, "OLD/keep.py")), [current])
        for name in ("../OLD/keep.py", "/OLD/keep.py", "AGENTS.md", "OLD/sub/tool.py"):
            self.assertFalse(list(cli.navigation(self.db, name, docs=True)))
        self.data[Path(aliases)] = b"changed"
        self.assertFalse(list(cli.navigation(self.db, "OLD/sub/tool.py")))

    def test_project_guides_and_ambiguous_active_names(self):
        project = "THOUGHT/LAB/AGENTS/cat_chat/"
        card, guide = project + "PROJECT_CARD.json", project + "START.md"
        root = "THOUGHT/LAB/CAT_CAS/active/"
        shared = [root + name + "/shared/README.md" for name in ("one", "two")]
        compass = root + "birth_of_a_compass/README.md"
        self.add_guides({card: '{"front_door":"START.md"}', guide: "start", compass: "current",
                         shared[0]: "one", shared[1]: "two", "LAW/CONTEXT/README.md": "rules"})
        for term, mode, limit, expected in [
            ("cat chat", "find", 2, [guide, card]), ("cat-chat", "find", 1, [guide]),
            ("AGENTS", "find", 3, [guide]), ("cat_chat", "docs", 3, [guide]),
            ("shared", "docs", 3, shared), ("Compass", "find", 1, [compass]),
            ("CONTEXT", "find", 3, ["LAW/CONTEXT/README.md"]),
        ]:
            self.assertEqual(list(cli.search(self.db, mode, term, limit)), expected, term)
        self.assertFalse(list(cli.navigation(self.db, "context")))

    def test_stale_search_hit_rejected(self):
        with patch.object(engines, "read_state", return_value={"semantic": {"slot": 0}}), \
             patch.object(engines, "sem_run", return_value=[[str(self.target), 1, "wrong"]]):
            self.assertEqual(list(cli.search(self.db, "find", "topic", 2)), [])

    def test_documents_fallback_also_checks_hashes(self):
        sha = self.db.execute("SELECT sha FROM files WHERE path=?", (str(self.source),)).fetchone()[0]
        with patch.object(engines, "docs_run", side_effect=PermissionError), \
             patch.object(engines, "lexical", return_value=[(str(self.target), "old"), (str(self.source), sha)]), \
             patch.object(live.graph, "digest", return_value=sha):
            self.assertEqual(list(cli.search(self.db, "docs", "test", 3)), [str(self.source)])

    def test_retry_waits_only_after_abort_and_is_bounded(self):
        old, meta = {"deferred": 100}, {"updated": "200"}
        self.assertFalse(engines.wait_for_quiet({}, meta, 220))
        self.assertTrue(engines.wait_for_quiet(old, meta, 220))
        self.assertFalse(engines.wait_for_quiet(old, meta, 320))
        self.assertFalse(engines.wait_for_quiet(old, {"updated": 1599}, 1600))

    def test_automatic_vault_missing_falls_back_but_explicit_request_fails(self):
        args = SimpleNamespace(command="discover", term="CAT_CAS", against=None, to=None,
                               limit=3, kind=None, no_vault=False, vault=False, include_reviewed=True)
        with cli.ExitStack() as stack, patch.object(cli, "vault_view", side_effect=OSError) as load, \
             patch.object(cli.graph, "suggestions", return_value=[]) as suggest:
            self.assertFalse(list(cli.query(args, self.db, stack)))
            self.assertFalse(suggest.call_args.kwargs["vault_slot"])
            args.no_vault = True
            self.assertFalse(list(cli.query(args, self.db, stack)))
            load.assert_called_once()
            args.no_vault, args.vault = False, True
            with self.assertRaisesRegex(ValueError, "vault"):
                list(cli.query(args, self.db, stack))

    def test_review_needs_receipt_and_both_current_endpoints(self):
        with patch.object(cli, "valid", return_value=True):
            self.assertGreaterEqual(len(cli.reviewed_pairs(self.db)), 4)
        with patch.object(cli, "valid", side_effect=lambda db, p, sha: "/_refactor/" not in p):
            self.assertFalse(cli.reviewed_pairs(self.db))

    def test_unknown_engine_rejected_before_lock(self):
        with self.assertRaises(ValueError):
            engines.refresh("../wrong")

    def test_only_explicitly_preserved_index_can_defer(self):
        result = SimpleNamespace(returncode=1, stdout=b"", stderr=b'{"status":"aborted_previous_preserved"}')
        with patch.object(engines.subprocess, "run", return_value=result), \
             patch.object(Path, "is_file", return_value=True), patch.object(Path, "is_dir", return_value=False):
            self.assertIsNone(engines.call_index({}))
            result.stderr = b"engine error"
            with self.assertRaises(RuntimeError):
                engines.call_index({})
