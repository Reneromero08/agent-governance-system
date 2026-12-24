"""Offline regression tests for the serial archive rebuild."""
import json
import unittest
from unittest.mock import Mock

from _refactor import rebuild_archived_lean as replay


class ArchiveChecks(unittest.TestCase):
    def test_coverage_and_order(self):
        projects = replay.inventory()
        queries = 0
        for root, modules in projects.items():
            with self.subTest(project=root):
                seen = set()
                for name, deps in replay.order(modules):
                    self.assertTrue(deps <= seen)
                    seen.add(name)
                self.assertEqual(seen, modules.keys())
                if "AxiomAudit" in modules:
                    expected = [s.split()[2] for s in modules["AxiomAudit"].read_text().splitlines()
                                if s.startswith("#print axioms ")]
                    queries += len(expected)
                    old = root / "axiom_audit_output.txt"
                    if old.exists():
                        replay.audit(old.read_text(), expected)
        self.assertEqual(queries, 2412)

    def test_receipt_covers_current_source_bytes(self):
        receipt = json.loads(replay.RECEIPT.read_text())
        inventory = replay.inventory()
        self.assertEqual(set(receipt["projects"]), {str(r.relative_to(replay.STAGES)) for r in inventory})
        for root, modules in inventory.items():
            with self.subTest(project=root):
                info = receipt["projects"][str(root.relative_to(replay.STAGES))]
                self.assertEqual(info["sources"], {str(p.relative_to(root)): replay.sha(p)
                                                   for p in modules.values()})
                self.assertEqual(info["flags"], replay.flags(root))
        self.assertEqual(receipt["modules"], 273)
        self.assertEqual(receipt["audits"], 2412)

    def test_accepted_reports(self):
        output = ("'First' does not depend on any axioms\n"
                  "'Second' depends on axioms: [propext,\n Quot.sound]\n")
        self.assertEqual(replay.audit(output, ["First", "Second"]),
                         {"First": [], "Second": ["Quot.sound", "propext"]})

    def test_bad_reports(self):
        good = "'X' does not depend on any axioms\n"
        for bad in ("", good * 2, good.replace("'X'", "'Y'"),
                    "'X' depends on axioms: [sorryAx]",
                    "'X' depends on axioms: [propext, custom]",
                    "'X' depends on axioms: [Lean.ofReduceBool]"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                replay.audit(bad, ["X"])

    def test_missing_dependency(self):
        with self.assertRaisesRegex(ValueError, "unresolved imports"):
            list(replay.order({"Only": Mock(**{"read_text.return_value": "import Absent"})}))
