"""Regression cases for the Lab root guard and retired migration entry points."""
import ast
import hashlib
from pathlib import Path
import unittest
from unittest.mock import patch

from _refactor import root_check as guard


BAD = b"root = next(p for p in here.parents if (p / '.git').exists())\n"


class RootGuard(unittest.TestCase):
    def test_parent_searches(self):
        for source in (BAD, b"for p in here.parents:\n if (p / '.git').is_dir(): break",
                       b"while p:\n marker = p / '.git'\n if marker.exists(): break",
                       b"for p in parents:\n if os.path.isdir(os.path.join(p, '.git')): break"):
            self.assertEqual(len(guard.checks(source)), 1)
        self.assertFalse(guard.checks(b"for p in parents:\n if (p/'.git'/'HEAD').is_file(): break"))
        self.assertFalse(guard.checks(b"root = env_paths.repo_root()  # ignores empty .git"))
        self.assertFalse(guard.checks(b"marker = (fixture / '.git').exists()"))

    def test_staged_blobs_and_rename(self):
        raw = (b":100644 100644 old new R090\0before.py\0after.py\0"
               b":000000 100644 zero added A\0new.py\0"
               b":000000 120000 zero link A\0linked.py\0")
        with patch.object(guard, "git", side_effect=[raw, BAD * 2, BAD, BAD]) as git:
            errors = list(guard.regressions())
        self.assertEqual(len(errors), 2)
        self.assertTrue(errors[0].startswith("after.py:2:"))
        self.assertTrue(errors[1].startswith("new.py:1:"))
        self.assertEqual([c.args[-1] for c in git.call_args_list[1:]], ["new", "old", "added"])

    def test_retired_scripts_point_to_intact_history(self):
        for name in ("consolidate_duplicates", "execute_batch_0a", "execute_batch_0b"):
            module = ast.parse(Path(__file__).with_name(name + ".py").read_bytes())
            doc = ast.get_docstring(module)
            ref = doc.split("git show ")[1].splitlines()[0]
            self.assertTrue(ref.endswith(f":THOUGHT/LAB/_refactor/{name}.py"))
            self.assertIn(hashlib.sha256(guard.git("cat-file", "blob", ref)).hexdigest(), doc)
            self.assertEqual([n.func.id for n in ast.walk(module) if isinstance(n, ast.Call)],
                             ["SystemExit", "main"])
