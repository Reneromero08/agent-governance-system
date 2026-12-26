import sqlite3
import unittest

from _refactor.repo_graph import SCHEMA
from _tools import compass_inventory as audit


class CompassInventory(unittest.TestCase):
    def test_draft_scope_history_and_incomplete_evidence(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(SCHEMA)
        paths = [audit.ROOT + k + ".holo" for k in "abcde"]
        a, b, c, d, e = paths
        for name in paths + ["outside.holo"]:
            db.execute("INSERT INTO files VALUES (?,?,1,?,0)", (name, "hash", name != e))
        db.executemany("INSERT INTO holo_pins VALUES (?,?,?,?)", [
            (a,b,"sources","hash"), (b,e,"sources","hash"), (c,d,"runtime","old")])
        db.execute("INSERT INTO holo_history VALUES (?,?,?,?)", (c,d,"commit","old"))
        db.executemany("INSERT INTO edges VALUES (?,?,'holo_input','sha256',0,'')",
                       [(a,b), (e,b)])
        data = audit.inventory(db)
        self.assertEqual((data["files"], data["distinct_hashes"], data["bytes"]), (4,1,4))
        self.assertEqual([r["status"] for r in data["inventory"]],
                         ["pins match", "inspect", "needs history", "no indexed pins"])
        self.assertEqual(data["inventory"][1]["consumers"], [a])
        db.execute("INSERT INTO gaps VALUES (?,0,'invalid holo input','sources')", (a,))
        self.assertEqual(audit.inventory(db)["counts"]["inspect"], 2)
        sums = audit.ROOT + "SHA256SUMS"
        db.execute("INSERT INTO files VALUES (?,?,1,1,0)", (sums, "manifest"))
        db.executemany("INSERT INTO edges VALUES (?,?,'hash_ref','sha256',0,?)",
                       [(sums, d, "line 2"), (d, a, "/geometry/coordinates/parent")])
        data = audit.inventory(db)
        item = data["inventory"][3]
        self.assertEqual(item["manifests"], [sums])
        self.assertEqual(item["consumers"], [])
        self.assertEqual(item["references"][0]["path"], a)
        self.assertEqual(item["status"], "no indexed pins")
        self.assertIn("1 content references", " ".join(audit.display(data, 5)))
