"""Shared CatOS and NEO instruction profile. No builds or model imports."""
import ast
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from CAT_CAS._lib.native_instructions import count_banned_insns

ROOT = Path(__file__).resolve().parents[1] / "active/birth_of_a_compass/neon_compass_aids"


class NativeInstructionChecks(unittest.TestCase):
    def test_only_instruction_column_counts(self):
        text = ("vaddps <label>:\n  0:\tvaddps\n  1:\t90\t\n"
                "  2:\t90\tnop # tzcnt\n  3:\t01 00\tadd %rax,(%rax)\n"
                "  4:\t00\tvzeroupper\n  5:\t00\tpdep %rax,%rbx,%rcx\n"
                "  6:\t00\tshlx %rax,%rbx,%rcx\n  7:\t00\tv\n")
        with patch.object(subprocess, "check_output", return_value=text) as dump:
            self.assertEqual(count_banned_insns(Path("example lib.so")), 3)
        dump.assert_called_once_with(["objdump", "-d", "example lib.so"], text=True)

    def test_restricted_profile_and_failed_tool(self):
        restricted = ("vaddpd andn bextr blsi blsmsk blsr bzhi mulx pdep pext "
                      "rorx sarx shlx shrx tzcnt").split()
        data = "".join(f"  1:\t00\t{name} %eax\n" for name in restricted)
        with patch.object(subprocess, "check_output", return_value=data):
            self.assertEqual(count_banned_insns(Path("test.o")), len(restricted))
        with (patch.object(subprocess, "check_output", side_effect=subprocess.CalledProcessError(1, "objdump")),
              self.assertRaises(subprocess.CalledProcessError)):
            count_banned_insns(Path("bad.o"))

    def test_all_five_consumers_use_the_shared_validator(self):
        for name in ("catos/v4/tests/test_v42_universal_knowability.py",
                     "catos/v4/tests/test_v43_eigen_buddy_v3.py",
                     "neo_catalytic_bridge/run_wave61_63_ckr_v2_master.py",
                     "neo_catalytic_bridge/run_wave64_breakthrough_suite.py",
                     "neo_catalytic_bridge/run_wave65_frontier_suite.py"):
            with self.subTest(name=name):
                tree = ast.parse((ROOT / name).read_bytes())
                imports = {alias.name for node in tree.body if isinstance(node, ast.ImportFrom)
                           and node.module == "CAT_CAS._lib.native_instructions" for alias in node.names}
                self.assertIn("count_banned_insns", imports)
                self.assertFalse(any(getattr(n, "name", None) == "count_banned_insns" for n in tree.body))
                self.assertTrue(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                                    and n.func.id == "count_banned_insns" for n in ast.walk(tree)))
