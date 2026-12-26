"""Fresh conditional panels on archived, scrambled, new and sealed sensors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grow.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from language import POINTS, REPEATS, VALIDATE, balanced, observe, patch, residual_votes

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "coordinate_repair"
sys.path.insert(1, str(PREVIOUS))
from repair_world import Bench, Sensor, Transfer, bits, rank, require

ARMS = ("native", "scrambled", "fresh", "quadratic", "cubic", "quartic", "clean", "sealed")
STABLE = ARMS[:-1]


def controls(old, target, native, seed):
    rng = np.random.default_rng(seed+17)

    def forms(n):
        while True:
            rows = rng.integers(1, 64, size=n).tolist()
            if rank(rows) == n:
                return rows, int(rng.integers(1 << n))

    def code(z, transform):
        rows, bias = transform
        return bias ^ sum(((r & z).bit_count() % 2) << i for i, r in enumerate(rows))

    mix = forms(6)
    scrambled = tuple(native[code(z, mix)] for z in POINTS)
    hidden = sum(1 << x for x in native)
    fresh = old
    for sign in (0, 1):
        pool = [x for x in scrambled if (old >> x & 1) == sign]
        fresh ^= sum(1 << int(x) for x in rng.choice(pool, 4, replace=False))

    def flat(d):
        for _ in range(10000):
            test = forms(d)
            correction = sum(1 << x for z, x in enumerate(scrambled) if code(z, test) == (1 << d)-1)
            if ((old ^ correction) & hidden).bit_count() == 32:
                return old ^ correction
        raise ArithmeticError("No balanced control")

    return scrambled, (target, target, fresh, flat(2), flat(3), flat(4), old, old)


class Search(Transfer):
    def stream(self, offset, width, count):
        # Eight branches. Keep prefix keys away from inherited forecast keys.
        return super().stream(offset+200 if offset < 1000 else offset, width, count)


class World:
    def __init__(self, row, source):
        b = Bench(source)
        i = row["index"]
        original = row["arms"]["deceptive"]
        rejected = original["policies"]["selective"]
        self.old = old = int(rejected["table"], 16)
        target = int(original["truth"], 16)
        require(i == source["index"] and not rejected["passed"] and b.words == tuple(row["chart"])
                and b.target(0) == old and b.target(4) == target, "Archived twin mismatch")
        self.phase = b.phase
        self.flip = b.flip
        self.native = b.words
        self.lab = lab = b.lab
        seed = 500000000+1000*i
        lab.tape.w = replace(lab.tape.w, seed=seed)
        lab.seed = seed
        lab.packet_loan = np.random.default_rng(seed+61)
        self.task = (row["task"][0] ^ 3, 1+(row["task"][1]-1+103) % 384)
        lab.info = dict(lab.info, index=5*i, seed=seed, k=self.task[0], delay=self.task[1])
        self.scrambled, tables = controls(old, target, self.native, seed)
        hidden = lab.sensors[0].hidden
        lab.sensors = [Sensor(hidden, t ^ b.flip) for t in tables]
        require(all(np.array_equal(s.pool[0], lab.sensors[0].pool[0]) for s in lab.sensors),
                "Familiar signs changed")
        self.frozen = set()
        self.hashes = {}

    def draw(self, branch, chart, check):
        count = VALIDATE if check else REPEATS
        if check != (branch in self.frozen):
            raise ValueError("Bad sample split")
        offset = 80+10*branch+5*int(check)
        starts = np.repeat(np.array(chart, dtype=np.uint8), count)
        values = self.lab.conditional(branch, offset, starts, sealed=ARMS[branch] == "sealed")
        self.hashes[f"{branch}-{int(check)}"] = sha256(values.tobytes()).hexdigest()
        return values.reshape(64, count)

    def measure(self, branch):
        name = ARMS[branch]
        chart = self.native if name == "native" else self.scrambled
        panel = self.draw(branch, chart, False)

        def run(policy):
            spent = set()

            def buy(indices):
                if branch in self.frozen or any(z not in POINTS for z in indices) or spent.intersection(indices):
                    raise ValueError("Repeated, invalid or late request")
                spent.update(indices)
                return panel[list(indices)].copy()

            result = policy(self.old, chart, buy)
            require(len(spent) == len(result["queries"]), "Uncharged observation")
            return result

        main = run(observe)
        fast = run(balanced)
        require(main["queries"][:len(fast["queries"])] == fast["queries"], "Unpaired comparison")
        programs = {s: main[s]["poly"] for s in ("early", "full") if s in main}
        if "poly" in fast:
            programs["balance"] = fast["poly"]
        if "full" in programs:
            programs["wide"] = main["widest"]
            if main["fixed"] is not None:
                programs["fixed"] = main["fixed"]
        tables = {p: patch(self.old, chart, poly) for p, poly in programs.items()}
        self.frozen.add(branch)
        # Generate once after all policies finish. A policy that held pays no check.
        check = self.draw(branch, chart, True)
        votes = residual_votes(self.old, chart, POINTS, check, VALIDATE)
        rest = [z for z in POINTS if z not in {x for x, _ in main["queries"][:48]}]
        details, transfers, test = {}, {}, None
        for policy, table in tables.items():
            hits = [n if (table ^ self.old) >> chart[z] & 1 else VALIDATE-n
                    for z, n in enumerate(votes)]
            passed = min(hits) >= 72 and 3*sum(hits) >= 2*64*VALIDATE
            d = dict(hits=sum(hits), worst=min(hits), passed=passed)
            if policy == "early":
                d["novel_pass"] = min(hits[z] for z in rest) >= 72 and (
                    3*sum(hits[z] for z in rest) >= 2*len(rest)*VALIDATE)
            if passed and name in STABLE:
                if test is None:
                    test = Search(self.lab, branch)
                if table not in transfers:
                    transfers[table] = test.evaluate(bits(table))
                d["transfer"] = transfers[table]
                if policy == "full" and d["transfer"]["choice"] is not None:
                    d["forecast"] = test.forecast(d["transfer"]["choice"], bits(table))
            details[policy] = d
        # The evaluator alone reads reference tables, after fitting and testing.
        truth = None if name == "sealed" else self.lab.sensors[branch].truth ^ self.flip
        return dict(main=main, balance=fast, scores=details, verification=votes,
                    truth=None if truth is None else hex(truth))

    def receipt(self):
        log = self.lab.receipt()
        keys = self.lab.randomness | self.lab.tape.used
        require(self.frozen == set(range(len(ARMS))) and not {17, 61}.intersection(keys),
                "Missing check or stream collision")
        return dict(**log, seed=self.lab.seed, streams=sorted(keys | {17, 61}),
                    hashes=self.hashes, phase=self.phase)
