"""Verify switch inputs, the counterfactual pairing and the numerical decision boundary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B switch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import unittest

from labio import HERE, ROOT, decode, digest, verified
from deploy import RANK_RULE, propose
from editor import student
from frames import independent
from geometry import export_memory, import_memory
from ledger import ident, span
from newblind import additional
from rank_trigger import COUNT_FIT
from switch import RANK_FIT, apparatus, subjects
from trigger import decide, draw, load


class Entry(unittest.TestCase):
    def test_same_reward_different_information(self):
        a = verified("trigger.json", COUNT_FIT)
        b = verified("independence.json", RANK_FIT)
        for x, y in zip(a["practice"], b["practice"], strict=True):
            self.assertEqual((x["ranks"], x["edits"]), (y["ranks"], y["edits"]))
            self.assertLessEqual(y["count"], x["count"])
        self.assertEqual(decide(a["practice"])[0], [True]*17)
        self.assertEqual(decide(b["practice"])[0], [x <= 5 for x in range(17)])
        with self.assertRaises(ValueError):
            load((ROOT/"trigger.holo").read_bytes(), RANK_RULE)

    def test_only_the_chosen_path_runs_live(self):
        cases = [dict(size=11, kind=k, sealed=False, seed=504716) for k in ("ordinary", "mixed")]
        episodes = [dict(survey=apparatus(c).survey(), trials=[]) for c in cases]
        raw = export_memory(episodes)
        reader = (HERE/"student.holo").read_bytes()
        payload = dict(survey=raw.decode(), pin=digest(raw), streams=[127, 127],
                       reader=reader.decode(), editor=(ROOT/"decorrelated.holo").read_text(),
                       count=(ROOT/"trigger.holo").read_text(), rank=(ROOT/"independence.holo").read_text())
        real = propose(dict(payload, controls=False))
        test = propose(dict(payload, controls=True))
        for ep, one, both in zip(episodes, real["plans"], test["plans"], strict=True):
            self.assertEqual(set(one), {"learned"})
            self.assertEqual(one["learned"], both["learned"])
            self.assertNotEqual(one["learned"]["invoked"], both["other"]["invoked"])
            enabled, off = sorted(both.values(), key=lambda v: not v["invoked"])
            self.assertEqual(off["inspected"], 0)
            obs = ep["survey"]
            first = draw(student(reader), obs, 3175127)
            ref = additional(obs, 127, student(reader), first, real["table"])
            self.assertEqual(enabled["drafts"], ref["drafts"])
            self.assertEqual(enabled["queue"], ref["queue"])
            self.assertEqual(enabled["trace"], ref["trace"])
            self.assertEqual(enabled["initial"], len(independent(obs, first)))

    def test_three_presentations(self):
        groups = {}
        for case in subjects():
            if case["kind"] != "dense":
                groups.setdefault(case["seed"], []).append(case)
        self.assertEqual(len(groups), 48)
        for group in groups.values():
            self.assertEqual({c["kind"] for c in group}, {"ordinary", "partial", "mixed"})
            self.assertEqual(len({c["stream"] for c in group}), 1)
            panels = [apparatus(c) for c in group]
            self.assertEqual(len({ident([d.pilots, d.public, d.tokens, [w[0] for w in d.wires]])
                                  for d in panels}), 1)
            from editor import columns
            cols = [columns([w[1] for w in d.wires], d.size) for d in panels]
            self.assertEqual({span(c) for c in cols}, {span(sum(cols, ()))})

    def test_archived_banks_and_switches(self):
        log = decode((ROOT/"switch_proposals.json").read_bytes())
        receipt = decode((ROOT/"switch_certificates.json").read_bytes())
        bank = import_memory((ROOT/"switched.holo").read_bytes(), receipt["hashes"]["switched.holo"])
        self.assertEqual(len(bank), 160)
        rule = load((ROOT/"independence.holo").read_bytes(), RANK_RULE)
        first = log["switches"]
        for choice, plan, ep in zip(first, log["plans"], bank, strict=True):
            go = rule[choice["rank"]]
            self.assertEqual(go, plan["learned"]["invoked"])
            self.assertEqual(not go, plan["other"]["invoked"])
            self.assertLessEqual(len(ep["trials"]), 8)
            self.assertTrue(all(t["word"] in plan["learned"]["queue"] for t in ep["trials"]))
        self.assertEqual(sum(x["decisions"]["shuffled"] for x in first),
                         sum(x["decisions"]["learned"] for x in first))

    def test_matched_outcomes(self):
        scores = decode((ROOT/"switch_scores.json").read_bytes())
        for group in scores["groups"].values():
            for name, g in group.items():
                arms = g["arms"]
                self.assertEqual(arms["always"], arms["count"])
                self.assertEqual(arms["always"], arms["count_shuffled"])
                for a in arms.values():
                    r = a["outcome"]
                    self.assertEqual(r["false_splits"], 0)
                    self.assertLessEqual(r["split"], r["possible"])
                    if name == "sealed":
                        self.assertEqual((r["installed"], r["possible"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
