"""Small full and incremental graph fixtures. Never execute research code."""
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from _refactor import ags_graph as cli, evidence_links as links, live_graph as live, research


def digest(data):
    return sha256(data).hexdigest()


def seal(coords):
    obj = dict(schema_family="CAT_CAS_HOLO_GEOMETRY", schema_version="1.4.0",
               geometry=dict(coordinates=coords))
    obj["object_digest"] = digest(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())
    return json.dumps(obj).encode()


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.home = links.COMPASS / "test"
        self.src = self.home / "reader.holo"
        self.driver = self.home / "reader.py"
        self.data = {self.driver: b"raise RuntimeError('never execute')"}
        stack = self.enterContext(ExitStack())
        stack.enter_context(patch.object(live.graph, "regular", side_effect=lambda p: p in self.data))
        stack.enter_context(patch.object(live.graph, "digest", side_effect=lambda p: digest(self.data[p])))
        stack.enter_context(patch.object(Path, "read_bytes", lambda p: self.data[p.relative_to(live.ROOT)]))
        stack.enter_context(patch.object(Path, "stat", return_value=SimpleNamespace(st_size=128)))
        stack.enter_context(patch.object(Path, "is_file", return_value=True))
        self.old = None

    def index(self):
        stamps = {p: (len(data), int(digest(data)[:8], 16), 0, 0, 1) for p, data in self.data.items()}
        live.index(self.db, ("abc", {}, stamps), self.old)
        self.old = stamps

    def edges(self, kind):
        return {(Path(a), Path(b)) for a, b in self.db.execute(
            "SELECT src,dst FROM edges WHERE kind=?", (kind,))}

    def test_sealed_paths_only_with_deltas_and_identical_bytes(self):
        sha = digest(self.data[self.driver])
        self.data[self.home / "unrelated.py"] = self.data[self.driver]
        sibling = self.home.parent / "code.lean"
        self.data[sibling] = b"example : True := trivial"
        self.data[self.src] = seal(dict(sources={"reader.py": sha}, runtime={"../code.lean": digest(self.data[sibling])},
                                        state=sha, data={"code.lean": digest(self.data[sibling])}))
        self.data[links.LAB / "other/file.holo"] = self.data[self.src]
        self.index()
        self.assertEqual(self.edges("holo_input"), {(self.src, self.driver), (self.src, sibling)})
        self.assertFalse(self.edges("hash_ref"))
        old = self.data.pop(self.driver)
        self.index()
        self.assertEqual(self.edges("holo_input"), {(self.src, sibling)})
        self.assertEqual(self.db.execute("SELECT detail FROM gaps WHERE reason='holo pin drift'").fetchone(),
                         (str(self.driver),))
        self.data[self.driver] = old
        self.index()
        self.assertIn((self.src, self.driver), self.edges("holo_input"))
        self.assertFalse(self.db.execute("SELECT 1 FROM gaps WHERE reason='holo pin drift'").fetchone())
        self.data[self.src] = self.data[self.src].replace(b"reader.py", b"other.py")
        self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='invalid holo record'").fetchone())

    def test_redirected_names_and_non_file_hashes(self):
        sha = digest(self.data[self.driver])
        self.data[self.src] = seal(dict(sources={name: sha for name in
            ("/reader.py", "./reader.py", "x/../reader.py", "../../../../../../other", "bad\\name")},
            runtime={"reader.py": "bogus"}, pre_digest=sha))
        self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertEqual(self.db.execute("SELECT count(*) FROM gaps WHERE reason='invalid holo input'").fetchone()[0], 6)
        with self.assertRaises(ValueError):
            links.coordinates(b'{"x":1,"x":2}')

    def test_previous_version_is_never_a_live_dependency(self):
        old = b"previous"
        self.data[self.src] = seal(dict(sources={"reader.py": digest(old)}))
        self.data[links.REGISTRY] = json.dumps(dict(history=[dict(
            record=research.relative(self.src), record_sha256=digest(self.data[self.src]),
            path=research.relative(self.driver), sha256=digest(old), revision="1"*40)])).encode()
        with patch.object(live.graph, "git", side_effect=[b"8", old]):
            self.index()
        self.assertFalse(self.edges("holo_input"))
        self.assertEqual(self.db.execute("SELECT revision FROM holo_history").fetchone(), ("1"*40,))
        self.data.pop(links.REGISTRY)
        self.index()
        self.assertFalse(self.db.execute("SELECT 1 FROM holo_history").fetchone())
        self.assertTrue(self.db.execute("SELECT 1 FROM gaps WHERE reason='holo pin drift'").fetchone())

    def test_transfer_invalidates_if_any_reviewed_file_changes(self):
        study = links.LAB / "FORMULA/study/VERDICT.md"
        report = self.home / "REPORT.md"
        self.data[study] = b"existing verdict"
        self.data[report] = b"observations"
        self.data[self.src] = seal(dict(graphs=digest(self.data[self.driver])))
        roles = dict(study=study, report=report, record=self.src, graphs=self.driver)
        pins = {k: dict(path=research.relative(p), sha256=digest(self.data[p])) for k,p in roles.items()}
        card = dict(id="fixture", questions=[57], method="MERA", topics="graph", finding="one result", limit="toy only",
                    pins=pins, evidence=["record"], bindings=[["record", "graphs", "graphs"]])
        self.data[links.REGISTRY] = json.dumps(dict(transfers=[card])).encode()
        self.index()
        def results():
            return list(research.transfers(self.db, "Q57", cli.valid, "FORMULA"))
        self.assertIn("toy only", results()[0])
        self.assertEqual(self.edges("research_transfer"), {(report, study)})
        self.assertEqual(self.edges("transfer_input"), {(self.src, self.driver)})
        self.assertEqual(self.edges("transfer_evidence"), {(report, self.src)})
        self.data[self.driver] = b"changed"
        self.assertIn("recheck", results()[0])
        with self.assertRaisesRegex(ValueError, "Stale transfer"):
            list(live.graph.trace(self.db, str(report), True, 1, ["research_transfer"], 1))
        self.index()
        for kind in links.TRANSFER_KINDS:
            self.assertFalse(self.edges(kind))
        self.assertIn("recheck", results()[0])
        pins["graphs"]["sha256"] = digest(self.data[self.driver])
        self.data[links.REGISTRY] = json.dumps(dict(transfers=[card])).encode()
        self.index()
        self.assertFalse(self.edges("research_transfer"))
        self.assertIn("incorrect transfer binding", self.db.execute(
            "SELECT detail FROM gaps WHERE reason='unverified transfer'").fetchone()[0])
