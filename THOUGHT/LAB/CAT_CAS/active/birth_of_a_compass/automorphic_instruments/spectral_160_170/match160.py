"""Use only anonymous triples to decide who needs a longer prefix.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate_band.py match --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reinterpret nearby candidates and reveal only unpaired prefixes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: assumes a complete paired panel and known measurement model
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from panel160 import HERE, STATES, WAVES, digest, load, require
from read160 import BLIND, FIXED, a
from ambiguity import decide
from predict import unique_pairs

MATCHES = HERE/"matches.json"
LIMIT = 30_000_000
STEPS = (10, 11, 13, 16)


def wave_order(n):
    return np.random.default_rng(538074).permutation(n).tolist()


def match(wave, prime):
    require(len(wave) == len(prime) and all(len(x) <= 3 for x in wave+prime),
            "Require anonymous triples or shorter incomplete readings")
    pairs, matrix = decide(wave, prime)
    edges = [[i, j, v] for i, row in enumerate(matrix)
             for j, v in enumerate(row) if v is not None and v <= LIMIT]
    return dict(reciprocal=[list(p) for p in pairs], strict=unique_pairs(matrix, LIMIT),
                eligible=edges, matrix_sha256=sha256(json.dumps(matrix).encode()).hexdigest())


def purchase(wave, read):
    """Only read(j, n) returns data. Column j pays for each extension to n."""
    budgets = [STEPS[0]]*len(wave)
    current = [read(j, n) for j, n in enumerate(budgets)]
    trace = []
    while True:
        result = match(wave, current)
        paired = {j for _, j in result["reciprocal"]}
        unresolved = [j for j in range(len(wave)) if j not in paired]
        extra = [[j, STEPS[STEPS.index(budgets[j])+1]] for j in unresolved
                 if budgets[j] != STEPS[-1]]
        trace.append(dict(unresolved=unresolved, extend=extra, budget=sum(budgets), **result))
        if not extra:
            return dict(budgets=budgets, trace=trace)
        for j, n in extra:
            budgets[j] = n
            current[j] = read(j, n)


def redacted_replay(wave, bank):
    paid = {}
    def read(j, n):
        require((j, n) not in paid, "Repeated request")
        paid[j, n] = bank[j][str(n)]
        return paid[j, n]

    outcome = purchase(wave, read)
    require(set(paid) == {(j, n) for j, b in enumerate(outcome["budgets"])
                          for n in STEPS if n <= b}, "Missing or excess request")
    # Build a separate interface that has no unused entries.
    replay = purchase(wave, lambda j, n: paid[j, n])
    require(replay == outcome, "An unpurchased reading affected the path")
    return dict(**outcome, accesses=len(paid))


def seal():
    files = (WAVES, BLIND, FIXED, Path(__file__))
    frozen = {f.name: digest(f) for f in files}
    waves = load(WAVES)["forms"]
    wave = [waves[i]["first_three"] for i in wave_order(STATES)]
    adaptive, fixed = (load(f)["rows"] for f in (BLIND, FIXED))
    require(len(adaptive) == len(fixed) == len(waves) == STATES, "Unexpected panel")
    bank = [{str(n): r[str(n)]["prediction"][:3] for n in a.PATH} for r in fixed]
    selection = redacted_replay(wave, bank)
    views = dict(adaptive=[r["prediction"][:3] for r in adaptive],
                 same_budget_8=[row[str(r["budget"])] for row, r in zip(bank, adaptive, strict=True)])
    views.update({str(n): [row[str(n)] for row in bank] for n in a.PATH})
    views["selective"] = [row[str(b)] for row, b in zip(bank, selection["budgets"], strict=True)]
    panels = {name: match(wave, prime) for name, prime in views.items()}
    for key in panels["selective"]:
        require(selection["trace"][0][key] == panels["10"][key] and
                selection["trace"][-1][key] == panels["selective"][key], "Policy replay drift")
    require(frozen == {f.name: digest(f) for f in files}, "Readings changed")
    return dict(inputs=frozen, panels=panels, selection=selection)
