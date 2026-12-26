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


def test_lineage_preserves_pointers_and_refuses_collisions_drafts_or_changed_bytes(monkeypatch):
    import json
    from hashlib import sha256
    from contextlib import closing
    from _tools import lab_drift

    prefix = lab_drift.PREFIX
    name = audit.ROOT[len(prefix):] + "nested.holo"
    def digest(data):
        return sha256(data).hexdigest()
    values = {"ok.py": b"one", "dup.py": b"two", "stale.py": b"three"}
    pins = {p: digest(raw) for p, raw in values.items()}
    obj = {"schema_family": "CAT_CAS_HOLO_GEOMETRY", "schema_version": "1.4.0",
           "geometry": {"coordinates": {"a/b~": [pins["ok.py"], pins["ok.py"],
                         pins["dup.py"], pins["stale.py"], digest(b"draft")]}}}
    obj["object_digest"] = digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())
    values[name] = json.dumps(obj).encode()
    pins[name] = digest(values[name])
    monkeypatch.setattr(audit, "inventory", lambda db: dict(head="f"*40, inventory=[
        dict(path="nested.holo", consumers=["x"], status="no indexed pins")]))
    def read(rev, paths, issues, indexed):
        for path in paths:
            if path == "stale.py":
                issues.append(path)
            else:
                yield path, values[path]
    monkeypatch.setattr(lab_drift, "blobs", read)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE files(path,sha)")
        db.executemany("INSERT INTO files VALUES (?,?)", [(prefix + p, h) for p, h in pins.items()]
                       + [(prefix+"other", pins["dup.py"]), (prefix+"draft", digest(b"draft"))])
        issues = []
        row, = audit.lineage(db, pins, issues)
        assert issues == ["stale.py"] and row["target"] == "ok.py" and row["unresolved_fields"] == 3
        assert row["fields"] == [f"/geometry/coordinates/a~1b~0/{i}" for i in range(2)]
        db.execute("INSERT INTO files VALUES ('copy',?)", (pins["ok.py"],))
        item, = audit.lineage(db, pins, [])
        assert not item["target"] and item["unresolved_fields"] == 5
        values[name] = values[name].replace(b'a/b~', b'changed')
        issues = []
        assert list(audit.lineage(db, pins, issues)) == [] and issues == [name]


def test_lineage_summary_counts_distinct_sources(monkeypatch):
    from types import SimpleNamespace
    from _tools import lab_inventory
    rows = [dict(path="used.holo", target=p, consumers=87) for p in ("a", "b")]
    rows.append(dict(path="weights.holo", target="", consumers=6, kind="no unique content match"))
    monkeypatch.setattr(lab_inventory, "audit", lambda *args: dict(
        head="1"*40, sources=2, inventory=rows, skipped=[]))
    request = SimpleNamespace(term="lineage", against=None, json=False, limit=2)
    summary, linked, unlinked = lab_inventory.show(None, request)
    assert "1/2" in summary and "2 matching files" in linked and "no unique" in unlinked
