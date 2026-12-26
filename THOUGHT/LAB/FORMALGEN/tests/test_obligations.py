"""Live kernel tests and conformance checks for the four obligation results."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from unittest import TestCase, mock

from FORMALGEN.formalgen import lean_certifier
from FORMALGEN.formalgen import obligation_library as lib
from FORMALGEN.formalgen import obligations as api
from QCAT_HOLO.p0 import check_runtime, observer


class ObligationTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = api.load_cases(api.DEMO)

    def test_all_units_and_experiment32_link(self):
        proof = lib.ObligationLibrary().verify()
        recorded = json.loads((api.DEMO.parent/"obligation_verification.json").read_text())
        self.assertEqual(proof, recorded)
        self.assertEqual(proof["kernel"], "lean_kernel_verified")
        self.assertEqual(len(proof["public"]), 34)
        self.assertEqual(len(proof["primary"]), 12)
        self.assertEqual(proof["experiment32"]["kernel"], "lean_kernel_verified")
        self.assertIn("FormalGen.Optimal.same_experiment", proof["experiment32"]["public"])

    def test_catalogue_layers_and_drift(self):
        library = lib.ObligationLibrary()
        for name, field, token in [
            ("forget.safe_iff", "proposition", "due"),
            ("interrupt.every_cut", "proposition", "abortAt"),
            ("survival.exact_report", "binders", "margin"),
            ("optimal.attained_optimum", "binders", "Feasible"),
            ("diary.original_ceiling", "binders", "Admissible"),
            ("wave11.bulk_quorum_survival_bound", "binders", "hdrop"),
        ]:
            self.assertIn(token, library.lookup(name)[field])
        with mock.patch.object(lib, "CATALOGUE_SHA256", "0"*64):
            with self.assertRaisesRegex(ValueError, "drift"):
                library.lookup("forget.safe_iff")
        library.manifest["forget"] = dict(library.manifest["forget"], sha256="0"*64)
        with self.assertRaisesRegex(ValueError, "drift"):
            library.certify(["forget"])

    def test_live_sweep_and_runtime_cuts(self):
        # Reconstruct the P0.3 future/debt rows from the actual observer.
        o = observer
        p = o.g.Program.encode([(0, r, 1, 0) for r in range(4)])
        totals, rows, contexts = Counter(), [], []
        for word in ("1000", "0010", "0100"):
            left, right = bytes(map(int, word)), bytes(4)
            run = o.prefix(p, left, right, 7)
            contexts.append(run.state)
            table = o.alternatives(run.law, run.state, Counter())
            a, b, debt = table[o.read_probes(run.checker, 127, Counter())]
            rows.append(dict(future=[a, b], permutation=[debt, 1 ^ debt]))
            check_runtime.verify_job((p, left, right, 7, o.BOTH), (a, b), totals, cuts=True)
        self.assertEqual(len(set(contexts)), 1)
        self.assertEqual(rows, self.rows)
        self.assertEqual((totals["interruptions"], totals["nonempty_repairs"], totals["loans"]),
                         (108, 72, 12))

    def test_live_demo_receipt_and_every_return(self):
        result = api.assess(self.rows)
        self.assertEqual(result, json.loads((api.DEMO.parent/"forgetting_receipt.json").read_text()))
        plan = result["plan"]
        self.assertEqual((plan["labels"], plan["bits"], plan["collision"]), (3, 2, [1, 2, 0]))
        self.assertFalse(plan["predictive_safe"])
        for i, row in enumerate(self.rows):
            for d, z in enumerate(row["permutation"]):
                label = plan["encode"][i][z]
                self.assertEqual(plan["decode"][z][label], [row["future"], d])

    def test_maximum_over_visible_states_and_label_reuse(self):
        # Three distinct permutations, but only two preimages at any fixed z.
        rows = [dict(future=[], permutation=p) for p in
                ([0, 1, 2, 3], [1, 0, 2, 3], [0, 1, 3, 2])]
        plan = api.assess(rows)["plan"]
        self.assertEqual((plan["labels"], plan["bits"]), (2, 1))
        self.assertNotEqual(plan["encode"][1], plan["encode"][2])
        # The fixed point in a three-symbol domain has a strictly smaller dictionary.
        plan = api.assess([dict(future=[0], permutation=p) for p in
                           ([0, 1, 2], [0, 2, 1])])["plan"]
        self.assertEqual(list(map(len, plan["decode"])), [1, 2, 2])
        self.assertEqual(plan["collision"], [0, 1, 1])

    def test_safe_after_debt_is_settled_and_zero_bit_case(self):
        rows = deepcopy(self.rows)
        rows[1]["permutation"] = [0, 1]
        plan = api.assess(rows)["plan"]
        self.assertTrue(plan["predictive_safe"])
        self.assertEqual((plan["labels"], plan["bits"], plan["collision"]), (2, 1, None))
        # A common non-involutive permutation is also safe. Undo is not forward.
        plan = api.assess([dict(future=[], permutation=[2, 0, 1])]*2)["plan"]
        self.assertTrue(plan["predictive_safe"])
        self.assertEqual((plan["inverse"][0], plan["bits"]), ([1, 2, 0], 0))

    def test_corrupted_certificates_cannot_pass(self):
        for field, wrong in (
            ("inverse", [[0, 1]]*3), ("bits", 3), ("labels", 2),
            ("collision", [0, 2, 0]), ("predictive_safe", True),
            ("encode", [[0, 0]]*3), ("decode", [[], []]),
        ):
            with self.subTest(field=field):
                plan = api._plan(self.rows)
                plan[field] = wrong
                with mock.patch.object(api, "_plan", return_value=plan), self.assertRaises(ValueError):
                    api.assess(self.rows)

    def test_no_missing_kernel_or_waiver(self):
        with mock.patch.object(lean_certifier, "find_lean_binary", return_value=None):
            with self.assertRaisesRegex(ValueError, "LEAN_UNAVAILABLE"):
                api.assess(self.rows)
        with self.assertRaises(ValueError):
            lib.ObligationLibrary().certify(["optimal"], "theorem free_bound : False := by sorry")

    def test_strict_input(self):
        for bad in ([], {}, [None], [{}], [{"permutation": [], "future": []}],
                    [dict(future=[1], permutation=[0, 0])],
                    [dict(future=[True], permutation=[0])],
                    [dict(future=["by decide"], permutation=[0])],
                    [dict(future=[0], permutation=[False])],
                    self.rows + [dict(future=[], permutation=[0, 1])],
                    self.rows + [dict(future=[0, 1], permutation=[0])]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                api.assess(bad)
        with mock.patch("sys.stdin", StringIO('[{"future":[],"future":[],"permutation":[0]}]')):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                api.load_cases("-")

    def test_cli_decisions(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(api.main(["--demo", "--require-predictive"]), 2)
        self.assertEqual(json.loads(out.getvalue())["proof"]["kernel"], "lean_kernel_verified")
        with mock.patch("sys.stdin", StringIO("[]")), redirect_stderr(StringIO()):
            self.assertEqual(api.main(["--assess", "-"]), 1)

    def test_survival_bound_and_abstention(self):
        # Balances 73, 173, ... share a residue. Two accepts cost 74 + 96.
        # Three reply fees cost 12, then service costs 60. 273 - 170 - 12 - 60 = 31.
        check = """
namespace FormalGen.Survival
theorem test_window :
    search 100 4 60 3 73 273 20 = (31, some 293) ∧
    search 100 4 60 2 73 273 20 = (35, none) ∧
    search 100 4 61 3 73 73 20 = (0, some 93) ∧
    report 8 (some 293) = none ∧ report 9 (some 293) = some 293 := by decide +kernel
end FormalGen.Survival
"""
        self.assertEqual(lib.ObligationLibrary().certify(["survival"], check)["kernel"],
                         "lean_kernel_verified")

    def test_non_tp_and_lax_upper_are_not_certificates(self):
        # A duplicated program earns double the score and violates normalization.
        check = """
namespace FormalGen.Optimal
theorem test_duality :
    ¬ TP (decoder ++ decoder : List (Column Rat 3)) ∧
    total (decoder ++ decoder) flagPrice = (10/8 : Rat) ∧
    energy (fun _ _ => (0,0)) (keep : Column Rat 3) < flagPrice keep ∧
    total decoder flagPrice < (6/8 : Rat) := by
  unfold TP
  decide +kernel
end FormalGen.Optimal
"""
        self.assertEqual(lib.ObligationLibrary().certify(["optimal"], check)["kernel"],
                         "lean_kernel_verified")
