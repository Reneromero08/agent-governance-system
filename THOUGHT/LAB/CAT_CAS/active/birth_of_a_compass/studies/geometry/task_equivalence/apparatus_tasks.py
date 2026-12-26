"""Private calibration and replay for the anonymous controller.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
import sys

import numpy as np

from discovery import measure

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fault_depth"))
from inspection import SETTINGS, PIVOTS, answer, require
from predicate import report
from purchases import bank, bench, outliers, peers, pop, resilient


class Bench:
    def __init__(self, seed=2681000):
        rng = Random(seed)
        self.worlds = rng.sample(SETTINGS, 62)
        self.columns = rng.sample(PIVOTS, 31)
        self.alphabet = [rng.sample(range(7), 7) for _ in self.columns]
        self.digest = sha256()
        self.rows, self.members, self.archive = bank(self.digest)
        self.tape = pop.tape_state()
        self.transport = np.random.default_rng(seed)

    def store(self, packets):
        return pop.transport(packets, self.transport, self.tape)

    def code(self, p, mask):
        return sum(1 << k for k, letter in enumerate(self.alphabet[p]) if mask >> letter & 1)

    def reference(self, x, p, mask):
        return answer(self.columns[p], self.code(p, mask), sum(self.worlds[x]))

    def fire(self, members, x, p, j, mask, rng, totals, faulty):
        row, flag = members[p][j]
        law = tuple(rng.sample(range(64), 64))
        operands = tuple(rng.randrange(64) for _ in range(2))
        offset = sum(self.worlds[x])
        code = self.code(p, mask)
        pivot = self.columns[p]
        output = []
        for flip in range(1+int(faulty)):
            delta = 0
            if flip:
                delta = next(k for k in range(1, 64)
                             if answer(pivot, code, offset+k) != output[0])
            value, cost, _ = peers.operate(row, law, operands, offset+delta,
                                           lambda ask: report(code, flag, ask), self.digest)
            totals[flip].update(cost)
            totals[flip].update(replies=1)
            output.append(value)
        return output

    def original(self):
        return [[(self.rows[i], flag) for i, flag in self.members[t]] for t in self.columns]

    def calibrate(self):
        members, rng, totals = self.original(), Random(2682000), [Counter()]

        def ask(x, p, j, mask):
            return self.fire(members, x, p, j, mask, rng, totals, False)[0]

        return self.store(measure(31, 62, ask)), totals[0]

    def install(self, additions, index):
        members, price, new = self.original(), Counter(), []
        rng = Random(2684000+index)
        for p in additions:
            t = self.columns[p]
            b = next(j for j in range(t % 64 or 64, 100000, 64)
                     if (1, j, j+1) not in self.rows and
                     outliers.drift.smooth(j) and outliers.drift.smooth(j+1))
            row = (1, b, b+1)
            law = tuple(rng.sample(range(64), 64))
            flag, cost, _ = peers.operate(row, law, (-t, -t), 0, resilient.identify, self.digest)
            require(flag in (0, 1), "Unregistered copy")
            saved, = self.store((bytes([p, flag]),))
            q, sign = saved
            require(q == p and (b-t) % 64 == 32*sign and len(members[q]) == 3,
                    "Bad fourth copy")
            members[q].append((row, sign))
            price.update(cost)
            new.append((p, t, b, sign))
        return members, dict(added=new, setup=price)

    def replay(self, plan, index):
        members, setup = self.install(plan.additions, index)
        require({q[:2] for q in plan.probes} ==
                {(p, j) for p, block in enumerate(members) for j in range(len(block))},
                "Incorrect installed inventory")
        rng = Random(2685000+index)
        totals = [Counter(), Counter()]
        for x, expected in enumerate(plan.words):
            words = [0, 0]
            for pos, (p, j, mask) in enumerate(plan.probes):
                bits = self.fire(members, x, p, j, mask, rng, totals, True)
                for k, bit in enumerate(bits):
                    words[k] |= bit << pos
            require(words[0] == expected and words[1] ^ words[0] == (1 << len(plan.probes))-1,
                    "Unreproducible bit")
        return dict(registrations=setup, clean=totals[0], inverted=totals[1])


class Task:
    """A command succeeds if any private 64-command tray hits. Return only one bit."""
    def __init__(self, bench, size, index):
        rng = Random(2683000+index)
        self.worlds = bench.worlds
        self.gates = [tuple(rng.sample(range(64), 64)) for _ in range(size)]
        self.pulses = 0

    def act(self, x, a):
        self.pulses += len(self.gates)
        return int(any([peers.lab.rig.hit((1, 1, 2), sum(self.worlds[x]), law, (a,))
                        for law in self.gates]))

    def oracle(self):
        # Independently invert every private chart after the controller commits.
        return tuple(sum(1 << a for a in {law.index((-1-sum(world)) % 64)
                                          for law in self.gates}) for world in self.worlds)
