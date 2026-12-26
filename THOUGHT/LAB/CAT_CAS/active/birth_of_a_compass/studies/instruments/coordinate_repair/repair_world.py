"""Pair the prior failed sensors with stable, indistinguishable and sealed controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B repair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from correction import ANCHORS, CHECK, PAIRS, REQUESTS, RESERVE, chart

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "coordinate_invention"
sys.path.insert(1, str(PRIOR))
from device import Lab, Sensor, require, setup
from synthesis import FULL, bits, rank
from transfer import Transfer


ARMS = ("original", "clean", "affine", "double", "deceptive", "sealed")
STABLE = ARMS[:4]


def controls(old, stress, hidden, words, seed):
    """Build balanced sensors in the physical orientation, outside the learner."""
    rng = np.random.default_rng(seed+17)
    columns = [sum(1 << x for z, x in enumerate(words) if (m & z).bit_count() % 2)
               for m in range(64)]

    def balanced(products):
        for _ in range(10000):
            forms = rng.integers(1, 64, size=2*products).tolist()
            if rank(forms) != len(forms):
                continue
            correction = columns[int(rng.integers(int(not products), 64))]
            if rng.integers(2):
                correction ^= hidden
            for u, v in zip(forms[::2], forms[1::2], strict=True):
                correction ^= columns[u] & columns[v]
            table = old ^ correction
            if (table & hidden).bit_count() == 32:
                return table
        raise ArithmeticError("No balanced sensor")

    ambush = stress
    for y in (0, 1):
        sites = [words[z] for z in RESERVE if stress >> words[z] & 1 == y][:4]
        require(len(sites) == 4, "No balanced flip")
        ambush ^= sum(1 << x for x in sites)
    return [stress, old, balanced(0), balanced(2), ambush, stress]


class Bench:
    def __init__(self, source):
        i = source["index"]
        info, tape, self.phase = setup(i)
        require(info["valid"] and info["axis"] == source["axis"] and
                info["start"] == source["start"], "Prior physical setup changed")
        frozen = source["devices"]["stress"]
        require(frozen["complete"] and not frozen["passed"], "Wrong starting cohort")
        self.support = int(source["full"]["support"], 16)
        self.old = int(frozen["table"], 16)
        self.words = chart(self.support)
        require(self.words is not None, "Not a six-dimensional packet plane")
        require(all(x in {self.words[z] for z in ANCHORS} for x, _ in frozen["queries"]),
                "Prior fit used held-out packets")
        self.lab = lab = Lab(info, tape)
        stress = lab.sensors[2]
        require(stress.truth == int(source["truth"][2], 16) and stress.hidden == FULL ^ self.support,
                "Failed sensor mismatch")
        pivot = (self.support & -self.support).bit_length()-1
        self.flip = FULL if (stress.truth ^ self.old) >> pivot & 1 else 0
        require((self.old ^ stress.truth ^ self.flip) & self.support == 0, "Familiar labels changed")
        # Keep the physical setup, replacing only the source of new samples.
        self.seed = seed = 30000000 + 1000*i
        tape.w = replace(tape.w, seed=seed)
        lab.seed = seed
        lab.packet_loan = np.random.default_rng(seed+61)
        self.task = (info["k"] ^ 5, 1+(info["delay"]-1+137) % 384)
        # Four index blocks leave each branch its own challenge key range.
        lab.info = dict(info, index=4*i, seed=seed, k=self.task[0], delay=self.task[1])
        truths = controls(self.old ^ self.flip, stress.truth, stress.hidden, self.words, seed)
        lab.sensors = [Sensor(stress.hidden, table) for table in truths]
        for s in lab.sensors:
            require(np.array_equal(stress.pool[0], s.pool[0]), "Control changed familiar emissions")
        self.keys = {(tuple(self.words[z] for z in zs), n): j
                     for j, (zs, n) in enumerate(REQUESTS.values())}
        low = sum(1 << self.words[z] for z in ANCHORS+PAIRS)
        require((truths[0] ^ truths[4]) & low == 0 and (truths[0] ^ truths[4]).bit_count() == 8,
                "Deceptive twin must agree on every repair request")
        self.cache = {}
        self.frozen = set()

    def sample(self, branch, slot, words, count):
        key = (branch, slot)
        if key not in self.cache:
            x = np.repeat(np.array(words, dtype=np.uint8), count)
            values = self.lab.conditional(branch, 80+20*branch+5*slot, x,
                                          sealed=ARMS[branch] == "sealed")
            panel = values.reshape(len(words), count)
            panel.setflags(write=False)
            self.cache[key] = panel
        return self.cache[key]

    def buyer(self, branch):
        def buy(words, n):
            if branch in self.frozen or (words, n) not in self.keys:
                raise ValueError("Invalid purchase or post-validation update")
            # Identical inputs with common randomness on all allowable requests.
            shared = 0 if ARMS[branch] == "deceptive" else branch
            return self.sample(shared, self.keys[words, n], words, n)
        return buy

    def verify(self, branch):
        if branch in self.frozen:
            raise ValueError("Validation retry")
        self.frozen.add(branch)
        return self.sample(branch, 3, [self.words[z] for z in RESERVE], CHECK)

    def target(self, branch):
        if ARMS[branch] == "sealed":
            return None
        return self.lab.sensors[branch].truth ^ self.flip

    def receipt(self):
        receipt = self.lab.receipt()
        keys = self.lab.tape.used | self.lab.randomness
        require(self.frozen == set(range(len(ARMS))), "Missing check")
        require(not keys.intersection((17, 61)), "Reused construction keys")
        receipt.update(phase=self.phase, seed=self.seed, streams=sorted(keys | {17, 61}),
                       panels={f"{b}-{j}": sha256(v.tobytes()).hexdigest()
                               for (b, j), v in self.cache.items()})
        return receipt


def downstream(bench, branch, proposals):
    reports = {}
    test = None
    for name, (table, info) in proposals.items():
        if info["passed"]:
            if test is None:
                test = Transfer(bench.lab, branch)
            if table not in reports:
                reports[table] = test.evaluate(bits(table))
            info["transfer"] = reports[table]
    selected, log = proposals["selective"]
    if log["passed"] and log["transfer"]["choice"] is not None:
        log["forecast"] = test.forecast(log["transfer"]["choice"], bits(selected))
