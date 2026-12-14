"""Four small controls for reading archived or live results. CPU and local files only."""
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch


LAB = Path(__file__).resolve().parents[1]
CAT = LAB / "CAT_CAS"
CUT = CAT / "active/birth_of_a_compass/self_expanding_compass/carrying_the_cut"


def cut_module(name):
    spec = importlib.util.spec_from_file_location(name, CUT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResearchBridges(unittest.TestCase):
    def test_cut_summary(self):
        raw = (CUT / "families.holo").read_bytes()
        audit = json.loads((CUT / "audit.json").read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(), audit["families"])
        rows = json.loads(raw)["geometry"]["coordinates"]["rows"]
        groups = defaultdict(set)
        for i, row in enumerate(rows):
            self.assertEqual(i, row["query"])
            self.assertEqual(row["bound"], row["counts"][-1])
            lo, hi = (int(x, 16) for x in row["pins"])
            self.assertFalse(lo & ~hi)
            key = (*row["base"], *row["counts"], row["attempts"])
            groups[key].add((lo ^ hi).bit_count())
        self.assertEqual((len(rows), len(groups)), (6296, 325))
        self.assertEqual(sum(len(v) > 1 for v in groups.values()), 127)
        self.assertEqual(sum(0 in v and len(v) > 1 for v in groups.values()), 48)
        wiring = cut_module("wiring")
        with patch.dict("sys.modules", wiring=wiring):
            Family = cut_module("family").Family
        queries = list(wiring.queries())
        bit = 1 << 55
        for index, width in ((34, 0), (60, 1)):
            row = rows[index]
            self.assertEqual((row["base"], row["counts"], row["attempts"]),
                             ([48, 0], [48, 48, 48, 48, 50], 4))
            lo, hi = (int(x, 16) for x in row["pins"])
            self.assertEqual((lo ^ hi).bit_count(), width)
            graph, sites = queries[index]
            self.assertEqual((graph, len(sites)), (("primary", 32, 2), 4))
            family = Family(wiring.graph(*graph), sites, row["flow"])
            self.assertEqual(family.condition(), (lo, hi))
            self.assertEqual(family.condition(inside=bit), None if index == 34 else (hi, hi))
            self.assertEqual(family.condition(outside=bit), (lo, lo))
            self.assertEqual(family.condition(), (lo, hi))

    def test_phase_and_restoration(self):
        import torch
        from _lib import receipt
        from EIGEN_HOLO.eigen_buddy.core.phase import circular_order
        phase = importlib.import_module("EIGEN_HOLO.holo.weights.pipeline.05_validate.phase.task1_plv")
        tape = torch.tensor([1., 3., 2., 4.], device="cpu").reshape(1, 4, 1)
        scaled = tape * 2
        baseline = phase.phase_loss(tape, tape, 1).item()
        self.assertLessEqual(baseline, torch.finfo(tape.dtype).eps)
        self.assertEqual(phase.phase_loss(scaled, tape, 1).item(), baseline)
        self.assertGreater(phase.phase_loss(tape.roll(1, 1), tape, 1).item(), baseline)
        self.assertTrue(torch.equal(circular_order(phase.analytic_heads(tape, 1), 1),
                                    circular_order(phase.analytic_heads(scaled, 1), 1)))
        before, after = (receipt.sha256_bytes(x.numpy().tobytes()) for x in (tape, scaled))
        bad = receipt.build_receipt("tape", "scale", before, after)
        self.assertTrue(any(e.startswith("R3:") for e in receipt.verify_receipt(bad)))
        self.assertEqual(receipt.verify_receipt(receipt.build_receipt("tape", "restore", before, before)), [])

    def test_discovery_and_authority(self):
        base = CAT / "dormant_gold/d07_pmu_carrier_tomography"
        record = json.loads((base / "DISCOVERY_AFFINITY_FIX_LOCAL_PAIRED_SUMMARY.json").read_bytes())
        control = record["local_paired_recomputed_result"]
        self.assertEqual(set(control["rounds"]), {"0", "1"})
        for row in control["rounds"].values():
            delta = row["R_primary"] - row["R_sham"]
            self.assertGreater(delta, 0)
            self.assertAlmostEqual(delta, row["D_local"], places=13)
            self.assertLess(row["max_abs_generic"] / delta, .25)
        self.assertIs(record["claim_emitted"], False)
        self.assertIs(record["small_wall_crossed"], False)
        status = json.loads((CAT / "active/small_wall_phase6/PHASE6_AUTHORITY.json").read_bytes())
        self.assertEqual(status["entry_mode"], "SOFTWARE_ENTERED_ONLY")
        self.assertIs(status["hardware_acquisition_authorized"], False)

    def test_geometry_and_labels(self):
        import numpy as np
        from _lib.qgt_lib.python import qgt
        from _lib.observability import conflict
        from _lib.spectral import participation_ratio
        rows = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]])
        spectra, identity = [], []
        for other in (rows, np.roll(rows, 1, axis=0)):
            values = np.linalg.eigvalsh(qgt.fubini_study_metric(other))
            self.assertAlmostEqual(qgt.participation_ratio(other), participation_ratio(values, atol=1e-10))
            spectra.append(tuple(values))
            identity.append(int(np.sum((rows @ other.T).argmax(axis=1) == np.arange(len(rows)))))
        self.assertEqual(identity, [4, 0])
        self.assertEqual(conflict(spectra, identity), (0, 1))
