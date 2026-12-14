"""Replay only the text edits of pinned D07 runners. No experiments execute."""
import ast
import hashlib
import itertools
import sqlite3
import unittest

from _refactor import d07_headers as d07, graph_audit as audit

ROOT = audit.graph.ROOT


def additions(tree, name):
    """Reconstruct the three computed enum lists from literal declarations."""
    def literal(key):
        node, = (s for s in tree.body if isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == key)
        return ast.literal_eval(node.value)

    if name == "mapodd_enum_lines":
        axes = ("PRESENTATIONS", "LIFECYCLES", "COMPOSITION_ORDERS", "ROLES")
        variants = itertools.product(*(literal(key) for key in axes))
        return ",\n".join(f"    RELATION_SPATIAL_CONTROL_MAPODD_{'_'.join(v).upper()} = {i}"
                          for i, v in enumerate(variants, 41))
    controls = literal({"control_lines": "CONTROL_DEFS", "extra_lines": "EXTRA_CONTROL_DEFS"}[name])
    return ",\n".join(f"    {key} = {value}" for value, key, _ in controls) + "\n"


def apply_header(script, text):
    """Interpret only the reviewed header replacements. Never import a runner."""
    tree = ast.parse(script)
    for func in tree.body:
        if not isinstance(func, ast.FunctionDef) or not func.name.startswith("patch_"):
            continue
        for stmt in func.body:
            if isinstance(stmt, ast.Expr) and ast.unparse(stmt).startswith("header.write_text("):
                return text
            if not isinstance(stmt, ast.Assign) or not isinstance(stmt.value, ast.Call):
                continue
            call = stmt.value
            method = ast.unparse(call.func)
            if method == "replace_once":
                _, old, new, _ = call.args
            elif method in {"text.replace", "htext.replace"}:
                old, new = call.args[:2]
            else:
                continue
            before = ast.literal_eval(old)
            if isinstance(new, ast.BinOp):
                after = ast.literal_eval(new.left) + additions(tree, new.right.args[0].id)
            else:
                after = ast.literal_eval(new)
            if text.count(before) != 1:
                raise ValueError(f"Expected one header anchor at line {stmt.lineno}")
            text = text.replace(before, after, 1)
    raise ValueError("Missing header write")


class HeaderTests(unittest.TestCase):
    def setUp(self):
        self.rows = d07.registry()
        self.header = (ROOT / d07.BASE / d07.HEADER).read_bytes()
        self.sha = hashlib.sha256(self.header).hexdigest()

    @staticmethod
    def read(path, expected=None):
        data = (ROOT / path).read_bytes()
        return data if expected is None or hashlib.sha256(data).hexdigest() == expected else None

    def test_all_reviewed_headers_reconstruct(self):
        delegated = {"prep_axis_composition_screen", "true_composition_replay_screen",
                     "offset2_handoff_decay_discovery"}
        seen, receipts, variants = set(), set(), set()
        for key, row in self.rows.items():
            if row["header_sha256"] == "-":
                continue  # Shared parent, no local header in this review.
            with self.subTest(screen=key):
                src = d07.directory(key) / "generated_source" / d07.MANIFEST
                proof = d07.review(self.rows, src, self.sha, self.read)
                self.assertIsNotNone(proof)
                text = self.header.decode().replace("\r\n", "\n")
                parent = None
                for name in d07.chain(self.rows, key):
                    script = self.read(d07.runner(name))
                    if parent:
                        self.assertIn(d07.runner(parent).name.encode(), script)
                    else:
                        self.assertIn(d07.BASE.name.encode(), script)
                    if name not in delegated:
                        text = apply_header(script, text)
                    parent = name
                    seen.add(name)
                self.assertEqual(text.encode(), self.read(src.with_name(d07.HEADER)))
                variants.add(text)
                if "receipt" in proof:
                    receipts.add(key)
        self.assertEqual(seen, set(self.rows))
        self.assertEqual(len(variants), 11)
        self.assertEqual(len(receipts), 14)
        self.assertNotIn("query_odd_lifecycle_probe", receipts)

    def test_missing_evidence_invalidates_chain(self):
        key = "balanced_phase_source_off_screen"
        src = d07.directory(key) / "generated_source" / d07.MANIFEST
        for missing in [d07.BASE / d07.HEADER, d07.BASE / d07.MANIFEST, src, src.with_name(d07.HEADER),
                        d07.directory(key) / d07.RECEIPT, *(d07.runner(k) for k in d07.chain(self.rows, key))]:
            with self.subTest(missing=missing):
                def read(path, expected=None):
                    return None if path == missing else self.read(path, expected)

                self.assertIsNone(d07.review(self.rows, src, self.sha, read))
        self.assertIsNone(d07.review(self.rows, src, "0"*64, self.read))
        self.assertIsNone(d07.review(self.rows, src.parent.parent / d07.MANIFEST, self.sha, self.read))
        for pin in ("header_sha256", "runner_sha256", "receipt_sha256"):
            with self.subTest(changed=pin):
                original = self.rows[key][pin]
                self.rows[key][pin] = "0" * 64
                self.assertIsNone(d07.review(self.rows, src, self.sha, self.read))
                self.rows[key][pin] = original
        self.rows[key]["parent"] = key
        with self.assertRaises(ValueError):
            d07.chain(self.rows, key)

    def test_trace_keeps_input_and_output_distinct(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(audit.graph.SCHEMA + "CREATE TABLE pins(path,sha,ptr);")
        key = "query_odd_lifecycle_probe"
        src = d07.directory(key) / "generated_source" / d07.MANIFEST
        header, original = src.with_name(d07.HEADER), d07.BASE / d07.HEADER
        for path in [src, header, original, d07.BASE / d07.MANIFEST, d07.runner(key)]:
            data = self.read(path)
            db.execute("INSERT INTO files VALUES(?,?,?,1,0)",
                       (str(path), hashlib.sha256(data).hexdigest(), len(data)))
        db.execute("INSERT INTO pins VALUES(?,?,?)", (str(src), self.sha, d07.POINTER))
        db.execute("INSERT INTO gaps VALUES(?,0,'ambiguous file hash',?)", (str(src), d07.POINTER))
        db.execute("UPDATE files SET tracked=0 WHERE path=?", (str(header),))
        self.assertNotIn("dst", next(audit.hashes(db)))
        db.execute("UPDATE files SET tracked=1")
        audit.decorate(db)
        self.assertEqual(set(db.execute("SELECT src,dst,kind FROM edges")), {
            (str(src), str(original), "hash_ref"),
            (str(header), str(original), "derived_from"),
            (str(header), str(d07.runner(key)), "generated_by"),
        })
        self.assertEqual(db.execute("SELECT count(*) FROM main.edges").fetchone(), (0,))
