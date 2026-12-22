import sqlite3
import unittest

from _refactor import connections, repo_graph
from _tools import harness_inventory as audit


class HarnessInventory(unittest.TestCase):
    def test_separate_variants_drafts_and_paired_replays(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(repo_graph.SCHEMA + connections.SCHEMA)
        def insert(path, name, signature="a", tracked=1):
            db.execute("INSERT INTO files VALUES (?, ?, 100, ?, 0)", (path, path, tracked))
            db.execute("INSERT INTO signals VALUES (?,?,7)", (path, f"function:{signature*64}:{name}"))
        for path in sorted(audit.PAIRED)[:2]:
            insert(audit.LAB + path, "main")
        insert("outside.py", "run_local")
        insert(audit.LAB + "run.py", "run_local")
        insert(audit.LAB + "different.py", "run_local", "b")
        insert(audit.LAB + "draft.py", "run_local", tracked=0)
        insert(audit.LAB + "other.py", "main")
        report = audit.inventory(db)
        group, = report["inventory"]
        self.assertEqual((group["name"], group["paired"], group["occurrences"]), ("main", 2, 2))
        self.assertEqual(group["sites"][0]["line"], 7)
        self.assertIn("paired replay", list(audit.display(report, 1))[-1])
