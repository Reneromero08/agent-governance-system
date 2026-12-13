"""Exercise live indexing in memory, without a checkout copy or background tasks."""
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

    def test_unknown_engine_rejected_before_lock(self):
        with self.assertRaises(ValueError):
            engines.refresh("../wrong")
