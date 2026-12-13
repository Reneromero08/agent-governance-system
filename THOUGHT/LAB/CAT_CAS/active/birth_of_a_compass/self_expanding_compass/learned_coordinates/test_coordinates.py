"""Regression tests for the public input boundary, edit traces and fresh scores.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
import unittest

from labio import HERE, ROOT, decode, digest, verified
from blind import EDITOR, METHODS, plan, propose
from devices import device, schedule
from editor import apply, choose, columns, menu, reload, student, transform
from fit import public_only
from frames import search
from ledger import ident, residual
from pointer import scores
from trial import FIT


class Coordinates(unittest.TestCase):
    def test_only_anonymous_input(self):
        fit = verified("fit.json", FIT)
        examples = public_only()
        self.assertEqual(len(examples), 48)
        self.assertTrue(all(set(x) == {"response", "lines"} for x in examples))
        self.assertEqual(ident(examples), fit["surveys"])
        self.assertEqual(fit["sensor_shots"], 0)
        self.assertEqual(fit["winner"], max(range(len(fit["evaluations"])),
                                            key=lambda i: fit["evaluations"][i]["reward32"]))
        with self.assertRaisesRegex(ValueError, "Extra worker input"):
            propose(dict(survey="", pin="", streams=[], reader="", editor="", wiring=[]))

    def test_editor_and_reader_have_distinct_types(self):
        with self.assertRaises(ValueError):
            reload((ROOT/"editor.holo").read_bytes()+b" ", EDITOR)
        raw = (HERE/"student.holo").read_bytes()
        with self.assertRaisesRegex(ValueError, "Unsupported producer"):
            reload(raw, digest(raw))

    def test_edit_matches_direct_token_score(self):
        table = scores(reload((ROOT/"editor.holo").read_bytes(), EDITOR))
        tab = [round(x*10**9) for x in table]
        obs = public_only()[0]
        cols = columns(obs["response"], obs["lines"])

        def direct(move):
            t, *donors = move
            return sum(tab[2*((r >> t) & 1)+(sum((r >> i) & 1 for i in donors) % 2)]
                       for r in obs["response"])

        edited, log = choose(table, obs)
        for step in log["trace"]:
            self.assertEqual(tuple(step), max(menu(len(cols)), key=direct))
            self.assertGreater(direct(step), 0)
            cols = apply(cols, step)
            obs = dict(obs, response=list(columns(cols, len(obs["response"]))))
        self.assertEqual(obs, edited)

    def test_cancellation_on_all_subsets(self):
        obs = device(dict(size=6, seed=4312107, kind="mixed", sealed=False)).survey()
        trace = [[2, 1, 4], [1, 2], [0, 3, 5]]
        edited = transform(obs, trace)
        self.assertNotEqual(edited["response"], obs["response"])
        for bits in range(1 << len(obs["response"])):
            word = [i for i in range(len(obs["response"])) if bits >> i & 1]
            self.assertEqual(bool(residual(obs["response"], word)),
                             bool(residual(edited["response"], word)))
        self.assertEqual(transform(edited, trace[::-1]), obs)
        for bad in ([[1, 1]], [[1, 0, 0]], [[0, 6]], [[2, -1]], [[0, 1]]*17):
            with self.assertRaises(ValueError):
                transform(obs, bad)
        self.assertEqual(choose([0]*4, obs)[1]["reason"], "stop")

    def test_cycle_guard_preserves_the_last_accepted_frame(self):
        obs = dict(lines=4, response=[1, 2, 4, 8])
        image, log = choose([1]*4, obs)
        self.assertEqual(log["reason"], "cycle guard")
        self.assertEqual(log["trace"], [[0, 1]])
        self.assertEqual(image, transform(obs, log["trace"]))
        self.assertNotEqual(image, obs)

    def test_original_controls_replay(self):
        obs = device(dict(size=9, seed=4312111, kind="mixed", sealed=False)).survey()
        reader = student((HERE/"student.holo").read_bytes())
        tables = dict(learned=[1]*4, initial=[0]*4, erased=[-1]*4, local=[0, -1, 0, 1])
        results = plan(obs, 81, reader, tables)
        for m in ("fixed", "full"):
            queue, diagnosis = search(reader, 81, obs, m == "full")
            self.assertEqual(queue, results[m]["queue"])
            self.assertEqual(diagnosis["drafts"], results[m]["drafts"])

    def test_ordinary_and_mixed_are_same_experiment(self):
        groups = {}
        for case in schedule():
            if case["kind"] != "dense":
                groups.setdefault(case["seed"], []).append(case)
        self.assertEqual(len(groups), 48)
        for pair in groups.values():
            self.assertEqual({c["kind"] for c in pair}, {"ordinary", "mixed"})
            self.assertEqual(pair[0]["stream"], pair[1]["stream"])
            a, b = map(device, pair)
            self.assertEqual((a.public, a.pilots, a.tokens), (b.public, b.pilots, b.tokens))
            self.assertEqual([x for x, _ in a.wires], [x for x, _ in b.wires])
            ca = columns([u for _, u in a.wires], a.size)
            cb = columns([u for _, u in b.wires], b.size)
            from ledger import span
            self.assertEqual((span(ca), span(cb)), (span(ca+cb),)*2)

    def test_bounds_and_seals(self):
        report = decode((ROOT/"scores.json").read_bytes())
        for group in report["groups"].values():
            for name, batch in group.items():
                self.assertEqual(set(batch["arms"]), set(METHODS))
                for arm in batch["arms"].values():
                    row = arm["outcome"]
                    self.assertEqual(row["false_splits"], 0)
                    self.assertLessEqual(row["tests"], 8*row["panels"])
                    self.assertLessEqual(row["split"], row["possible"])
                    if name == "sealed":
                        self.assertEqual((row["installed"], row["possible"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
