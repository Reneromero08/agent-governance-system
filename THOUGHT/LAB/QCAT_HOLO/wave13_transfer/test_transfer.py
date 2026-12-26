"""Regression checks independent of the scored draw. These never open a target."""
import unittest
from FORMALGEN.formalgen.theorem_library import TheoremLibrary
from .decision import margin, specialize
from .grading import historical, check_case
from .trial import call, seals
from .questions import key


class TransferTests(unittest.TestCase):
    def test_index_and_historical_scope(self):
        seals()
        lib = TheoremLibrary()
        row = lib.lookup("wave11.bulk_quorum_survival_bound")
        self.assertIn("hdrop", row["binders"])
        self.assertIn("dropped", row["proposition"])
        self.assertEqual(historical()["coverage"]["28"], 256)
        self.assertEqual(historical()["even"], 14)
        with self.assertRaises(KeyError):
            lib.lookup("wave11.all_modes_survive")

    def test_lean_refuses_errors(self):
        for term in ["(1 : Int) = 2 := by decide", "False := by sorry"]:
            with self.assertRaises(ValueError):
                TheoremLibrary().certify(["wave7"], "theorem bad : "+term)

    def test_sign_boundary(self):
        # r=2, e=1. A true margin of exactly zero means compatible boxes.
        seq = [margin([[0], [x]], ["left","right"], 2, 1) for x in [2,3,6,7]]
        self.assertEqual([r["label"] for r in seq], ["no","defer","defer","yes"])
        proof = TheoremLibrary().certify(["wave7"], specialize(seq))
        self.assertIn("QCHTransfer.case03", proof["public"])

    def test_wrong_record(self):
        job = dict(layout=list(range(24)), keep=[0], request=[0,1])
        forecast, log = call("formal", "resident24", [job])
        self.assertEqual(forecast["labels"], ["no"])
        self.assertEqual(forecast["bridge"], key(specialize(forecast["certificates"]).encode()))
        result = dict(label="yes", readings=[[0],[1],[2]], answers=[0,1,2])
        failed = check_case("resident24", job, result, forecast["certificates"][0])["checks_failed"]
        self.assertIn("calibration", failed)
        self.assertIn("infeasible intersection", failed)

    def test_mask(self):
        self.assertEqual(margin([[1,5],[1,5],[2,5]], [0,0,1], 0, 0)["label"], "yes")


if __name__ == "__main__":
    unittest.main()
