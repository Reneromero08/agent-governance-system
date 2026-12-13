"""Check the new policies against the original interfaces and replay their actual choices.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B follow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random
import unittest

from labio import ROOT, HERE, decode, verified
from blind import plan
from devices import schedule
from editor import reload, student
from follow import TRAINED, fresh_cases
from geometry import import_memory
from newblind import ARMS, DECORRELATED, RELATIVE, additional
from pointer import generate, scores
from relative import advantage


class Relative(unittest.TestCase):
    def test_matched_studies_use_disjoint_devices(self):
        fresh = fresh_cases()
        for name in ("stream", "seed"):
            self.assertTrue(set(c[name] for c in fresh).isdisjoint(c[name] for c in schedule()))
        self.assertEqual(112, len(fresh))

    def test_frozen_fits(self):
        fit = verified("relative_fit.json", TRAINED)
        for name, key in (("relative", RELATIVE), ("decorrelated", DECORRELATED)):
            model = reload((ROOT/(name+".holo")).read_bytes(), key)
            doc = fit[name]
            self.assertEqual(advantage(scores(model)), doc["table"])
            self.assertEqual(advantage(scores(model, True)), [0]*4)
            self.assertEqual(len(doc["evaluations"]), 193)
            self.assertEqual(doc["winner"], max(range(193),
                             key=lambda i: doc["evaluations"][i]["reward32"]))

    def test_extra_arms_use_identical_drafting(self):
        d = decode((ROOT/"follow_proposals.json").read_bytes())
        receipt = decode((ROOT/"follow_certificates.json").read_bytes())
        episodes = import_memory((ROOT/"follow_carry.holo").read_bytes(),
                                 receipt["hashes"]["follow_carry.holo"])
        reader = student((HERE/"student.holo").read_bytes())
        for case, ep in zip(d["cases"][:5], episodes[:5], strict=True):
            obs, s = ep["survey"], case["stream"]
            rng = Random(3175000+s)
            first = [generate(reader, obs, rng) for _ in range(16)]
            out = plan(obs, s, reader, d["tables"])
            for name in ("learned", "initial", "local"):
                self.assertEqual(out[name], additional(obs, s, reader, first, d["tables"][name]))

    def test_blind_controls_and_all_copies(self):
        scores = decode((ROOT/"follow_scores.json").read_bytes())
        for g in scores["groups"].values():
            for kind, group in g.items():
                self.assertEqual(set(group["arms"]), set(ARMS))
                for a in group["arms"].values():
                    row = a["outcome"]
                    self.assertEqual(row["copies"], 4*row["panels"])
                    self.assertEqual(row["false_splits"], 0)
                    self.assertLessEqual(row["split"], row["possible"])
                    if kind == "sealed":
                        self.assertEqual((row["installed"], row["possible"]), (0, 0))
                self.assertEqual(group["arms"]["fixed"]["split"], group["arms"]["erased"]["split"])


if __name__ == "__main__":
    unittest.main()
