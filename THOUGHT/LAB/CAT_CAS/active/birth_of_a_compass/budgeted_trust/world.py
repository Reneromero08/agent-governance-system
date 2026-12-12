"""Make matched cases and charge a private simulated instrument per request.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 budget independent checks under hidden faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: ordered sums and simulated sensor costs
OFF-FRAME: resolves a value for calibration
"""
from functools import lru_cache
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
from random import Random
import sys
from typing import NamedTuple

import numpy as np
from trust import PREMIUM, View, valuation

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent/"selective_resolution"
sys.path.insert(1, str(PREVIOUS))
import policy
from run import encode, receipt, require, tape_state, transfer

BUDGETS = (0, 50, 100, 200, 400, 800)
SCENARIOS = ("uniform0", "uniform1", "uniform5", "uniform10", "uniform25",
             "step", "moving", "silent", "ordinary", "coherent", "shared")
SEEDS = tuple(range(538110, 538126))
BLOCKS = 20
TWINS = [item for item in json.loads((PREVIOUS/"faults.json").read_bytes())
         ["primes"]["twins"] if item["cap"] == 2]
require(len(TWINS) == 6, "Changed challenge panel")


class Episode(NamedTuple):
    public: View
    truth: tuple
    rest: tuple
    premium: tuple
    fault: bool
    twin: bool


def decompose(n):
    base, exps = 1, {}
    for p in range(2, n+1):
        if n == 1:
            break
        if n % p:
            continue
        e = valuation(n, p)
        n //= p**e
        base *= p**min(2, e)
        if e >= 2:
            exps[p] = e
    return base, exps


FACTORS = [None]+[decompose(n) for n in range(1, 1001)]
ORDINARY = [(a, c-a, c) for c in range(2, 1001) for a in range(1, c//2+1)
            if gcd(a, c) == 1 and sum(bool(FACTORS[t][1]) for t in (a, c-a, c)) >= 2]


@lru_cache(None)
def source(twin, code):
    if twin:
        item = TWINS[code//2]
        x, y = map(tuple, item["rows"])
        if code % 2:
            x, y = y, x
        slots = tuple(map(tuple, item["slots"]))
        e = {p: valuation(n, p) for n, ps in zip(x, slots) for p in ps}
        base = list(x)
        for i, ps in enumerate(slots):
            for p in ps:
                base[i] //= p**(e[p]-2)
        base = tuple(base)
    else:
        x, y = ORDINARY[code], None
        base = tuple(FACTORS[t][0] for t in x)
        slots = tuple(tuple(FACTORS[t][1]) for t in x)
        e = {p: power for t in x for p, power in FACTORS[t][1].items()}
    plan = policy.selective(slots)
    rest = tuple((p, i) for i, ps in enumerate(slots) for p in ps if (p, i) not in plan)
    require(plan and rest and len({i for _, i in rest}) == 1, "Invalid plan")
    return x, y, base, slots, e, plan, rest


def episode(sc, bank, twin, code, fault, target, up):
    x, y, base, slots, exact, plan, rest = source(twin, code)
    e = exact.copy()
    if fault:
        if twin:
            for p, i in (plan+rest if sc in ("coherent", "shared") else plan):
                e[p] = valuation(y[i], p)
        else:
            p, _ = plan[target]
            e[p] += 1 if e[p] == 2 or up else -1
    distance = sum(e[p] != exact[p] for p in e)
    require(distance == fault*(2 if sc in ("coherent", "shared") else 1), "Bad injection")
    v = View(bank, base, slots, tuple((p, i, e[p]) for p, i in plan), rest)
    return Episode(v, x, tuple(e[p] for p, _ in rest), y if fault and sc == "shared" else x,
                   fault, twin)


def stream(sc, seed, tape):
    world = Random(seed)
    inject = Random(seed+100000)
    hot = inject.sample(range(4), 2)
    rng = np.random.default_rng(seed)
    for block in range(BLOCKS):
        counts = [12, 12, 13, 13]
        world.shuffle(counts)
        selection = []
        for bank, count in enumerate(counts):
            if sc in ("silent", "coherent", "shared"):
                count = 25
            if sc == "ordinary":
                count = 0
            for i in range(25):
                twin = i < count
                code = world.randrange(2*len(TWINS) if twin else len(ORDINARY))
                size = len(source(twin, code)[5])
                selection.append((bank, twin, code, world.randrange(size), world.randrange(2)))
        world.shuffle(selection)
        # Reuse a permutation so uniform settings are nested at each block.
        order = inject.sample(range(100), 100)
        if sc in ("moving", "silent"):
            order = [i for i in order if selection[i][0] == hot[block//10]]
        number = int(sc[7:]) if sc.startswith("uniform") else 10
        if sc == "step":
            number = 1 if block < 10 else 25
        changed = set(order[:number])
        packet = [[b, t, c, i in changed, j, u] for i, (b, t, c, j, u) in enumerate(selection)]
        raw = json.loads(transfer(json.dumps(packet, separators=(",", ":")).encode(), rng, tape))
        cases = [episode(sc, *row) for row in raw]
        require(sum(case.fault for case in cases) == number, "Rate error")
        yield cases


def instrument(cases, budget):
    paid = {}
    left = budget

    def request(key):
        nonlocal left
        i = key[0]
        require(0 <= i < len(cases) and key not in paid, "Illegal request")
        case = cases[i]
        if len(key) == 1:
            left -= len(case.rest)
            answer = case.rest
        else:
            _, p, h = key
            owners = [j for j, ps in enumerate(case.public.slots) if p in ps]
            require(len(owners) == 1 and h > case.public.cap, "Not a refinable prime")
            left -= PREMIUM
            answer = case.premium[owners[0]] % (p**h) == 0
        require(left >= 0, "Block overspend")
        paid[key] = answer
        return answer

    return request, paid


def sources():
    return {p.name: sha256(p.read_bytes()).hexdigest() for p in
            [HERE/"PROTOCOL.md", HERE/"trust.py", HERE/"experiment.py", Path(__file__),
             PREVIOUS/"policy.py", PREVIOUS/"run.py", PREVIOUS/"faults.json",
             PREVIOUS.parent/"automorphic_instruments"/"apparatus.py"]}
