"""On-demand graph audits use data only. A draft is never a confirmed target."""
import ast
from hashlib import sha256
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock, patch

from _lib import experiments
from _tools import lab_inventory as lab


class ExperimentTests(unittest.TestCase):
    def test_distinct_valid_names_and_finite_values(self):
        for data in (b'{"a":{"x":1,"x":2}}', b'NaN', b'[1e999]'):
            with self.subTest(data=data), self.assertRaises(ValueError):
                experiments.decode(data)
        with patch.object(Path, "open") as create:
            for value, mode in (({"ok": [{1: True}]}, False), ([], None)):
                with self.assertRaises(ValueError):
                    experiments.record("result", value, check=mode)
            create.assert_not_called()

    def test_no_partial_comparison_or_implicit_conversions(self):
        called = Mock(return_value=1)
        with self.assertRaises(ValueError):
            experiments.compare_blocks("run", {"a": 1, "b": 2}, {"a": called})
        called.assert_not_called()
        with self.assertRaises(ValueError):
            experiments.compare_blocks("run", {"a": True}, {"a": called})
        self.assertEqual(experiments.compare_blocks("run", {"a": 1}, {"a": called}), 1)

    def test_pin_and_path_drift(self):
        here = Path(__file__).parent
        name = "lab_inventory.py"
        data = (here / name).read_bytes()
        pins = {name: sha256(data).hexdigest()}
        self.assertEqual(experiments.inputs(here, pins)[name], data)
        for invalid in ({}, {name: "0" * 64}, {"../x": pins[name]}):
            with self.assertRaises(ValueError):
                experiments.inputs(here, invalid)


class InventoryTests(unittest.TestCase):
    def test_literal_edges_without_running_code(self):
        tree = ast.parse("""
here = Path(__file__).resolve().parent
raise RuntimeError('never execute')
def main():
    dst = here / 'fact.json'
    dst.write_text(json.dumps(values))
    (here / 'ignored.json').write_text(json.dumps(values))
    make_path().write_text(json.dumps(values))
""")
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE meta(k,v);
            INSERT INTO meta VALUES ('head','revision');
            CREATE TABLE files(path,sha,tracked);
            INSERT INTO files VALUES ('THOUGHT/LAB/a/fact.json','one',1),
                                     ('THOUGHT/LAB/a/ignored.json','two',0);
        """)
        with patch.object(lab, "_sources", return_value=[("a/job.py", tree)]):
            edge, = lab.audit(db, "writers")["inventory"]
        self.assertEqual((edge["target"], edge["line"]), ("a/fact.json", 6))
