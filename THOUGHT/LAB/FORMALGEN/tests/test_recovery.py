"""Live, deterministic FormalGen checks. No data draw or transient Lean sources."""
from copy import deepcopy
import json
from unittest import TestCase, mock

from FORMALGEN.formalgen import lean_certifier
from FORMALGEN.formalgen import recovery as api
from FORMALGEN.formalgen import recovery_library as lib
from QCAT_HOLO.q57_recovery.exp32 import diary


class RecoveryTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.requests = api.load_cases(api.DEMO)

    def test_library_and_scope(self):
        library = lib.RecoveryLibrary()
        self.assertIn("Admissible", library.lookup("diary.original_ceiling")["binders"])
        self.assertIn("IdentityOnUnits", library.lookup("diary.repaired_channel")["proposition"])
        self.assertIn("SquareRootCertificate", library.lookup("flagged.fixed_marginal_gap")["proposition"])
        self.assertIn("Span", library.lookup("stream.sequential_support")["proposition"])
        self.assertIn("hdrop", library.lookup("wave11.bulk_quorum_survival_bound")["binders"])
        with self.assertRaises(KeyError):
            library.lookup("stream.free_recovery")
        with mock.patch.object(lib, "CATALOGUE_SHA256", "0"*64):
            with self.assertRaisesRegex(ValueError, "drift"):
                library.lookup("diary.repaired_channel")
        library.manifest["diary"] = dict(library.manifest["diary"], sha256="f"*64)
        with self.assertRaisesRegex(ValueError, "drift"):
            library.certify(["diary"])

    def test_live_proofs(self):
        proof = lib.RecoveryLibrary().verify()
        self.assertEqual(proof["kernel"], "lean_kernel_verified")
        self.assertEqual(len(proof["primary"]), 4)
        self.assertEqual(len(proof["public"]), 25)
        self.assertIn("FormalGen.Stream.isometry_on_span", proof["public"])
        self.assertIn("FormalGen.Recovery.bounded_requires_execution", proof["public"])

    def test_demo_and_live_receipt(self):
        result = api.assess(self.requests)
        cases = result["cases"]
        self.assertEqual([tuple(row["levels"].values()) for row in cases],
                         [(0,0,0),(1,1,1),(1,0,0),(1,0,0),(1,0,0),
                          (1,0,0),(1,1,0),(1,1,0),(1,1,1)])
        self.assertEqual(cases[5]["achieved"], "1/2")
        self.assertEqual(cases[7]["over"], ["receiver_two"])
        self.assertEqual(cases[8]["bill"], self.requests[8]["budget"])
        self.assertEqual(cases[8]["achieved"], "1")
        self.assertIsNone(cases[4]["achieved"])
        self.assertEqual(result, json.loads((api.DEMO.parent/"recovery_receipt.json").read_bytes()))

    def test_program_specific_cost_and_every_cap(self):
        valid = self.requests[-1]
        variants = []
        for k, cost in valid["budget"].items():
            if cost:
                changed = deepcopy(valid)
                changed["budget"][k] -= 1
                variants.append(changed)
        redundant = deepcopy(valid)
        redundant["program"]["gates"] += ["cz23", "cz23"]
        hidden = deepcopy(valid)
        hidden["program"]["inputs"] = ["q0", "q1", "q2", "q3"]
        rows = api.assess(variants+[redundant, hidden])["cases"]
        for row in rows[:-1]:
            self.assertEqual(row["achieved"], "1")
            self.assertTrue(row["levels"]["executable"])
            self.assertFalse(row["levels"]["bounded"])
            self.assertEqual(len(row["over"]), 1)
        self.assertEqual(rows[-2]["bill"]["receiver_two"], 4)
        self.assertEqual(rows[-1]["reasons"], ["receiver_port_mismatch"])

    def test_missing_kernel_never_certifies(self):
        with mock.patch.object(lean_certifier, "find_lean_binary", return_value=None):
            with self.assertRaisesRegex(ValueError, "LEAN_UNAVAILABLE"):
                api.assess(self.requests[-1:])

    def test_forged_program_execution_is_refused(self):
        # Different implementation results must not become a certificate even
        # when the fabricated matrix has the expected Bell score.
        pinned = diary.audit()
        receive = diary.receive

        def changed(blocks, gates):
            out = receive(blocks, gates)
            out[0, 1, 1, 0] += 1  # outside the four entries used by Bell overlap
            return out

        with mock.patch.object(diary, "audit", return_value=pinned), \
             mock.patch.object(diary, "receive", side_effect=changed):
            with self.assertRaisesRegex(ValueError, "failed|false|error"):
                api.assess(self.requests[-1:])

    def test_bad_data_cannot_supply_evidence(self):
        valid = self.requests[-1]
        for changes in (
            {"target": .5}, {"target": "0"}, {"target": "1/0"}, {"target": "3/2"},
            {"target": "1 := by decide"}, {"code": "flagged"}, {"achieved": "1"},
            {"program": {"inputs": ["q2","q3"], "gates": ["cx03"]}},
            {"program": {"inputs": ["q2","q3"], "gates": [], "cost": 0}},
            {"budget": {}}, {"budget": dict(valid["budget"], receiver_two=True)},
            {"budget": dict(valid["budget"], borrowed_qubits=-1)},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                api._validate(dict(valid, **changes))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"budget":null,"budget":null}', object_pairs_hook=api.unique)

    def test_new_rule_cannot_be_waived_by_a_hole(self):
        with self.assertRaisesRegex(ValueError, "LEAN_AUDIT_FAIL"):
            lib.RecoveryLibrary().certify(["diary"], "theorem broken : False := by sorry")
