"""Compute prediction and intervention errors across the complete single-digit menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grade188.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from decimal import Decimal as D
from statistics import median

from digitbase import ARMS, P, digit, micro, require, seven

LIMIT = D(".003")


def dec(x):
    return D(str(x))


def mean2(v):
    return sum(x*x for x in v)/len(v)


def describe(v):
    a = list(map(abs, v))
    return dict(n=len(a), mse=float(mean2(v)), mae=float(sum(a)/len(a)),
                maximum=float(max(a)), median=float(median(a)),
                passed=sum(x <= LIMIT for x in a))


def compare(x, y):
    pairs = list(zip(x, y, strict=True))
    moves = [(a, b) for a, b in pairs if a != b]
    return dict(same=len(x)-len(moves),
                win=sum(abs(a) < abs(b) for a, b in pairs),
                lose=sum(abs(a) > abs(b) for a, b in pairs),
                changed=len(moves),
                gained=sum(abs(a) <= LIMIT < abs(b) for a, b in pairs),
                lost=sum(abs(b) <= LIMIT < abs(a) for a, b in pairs))


def ablations(choices, outcomes, ordered, raw):
    methods = ("fixed", "refit")
    decisions = {m: Counter() for m in methods}
    responses = {m: [] for m in methods}
    error = {k: [] for k in (*ARMS, "round2", "all", "oracle", "uniform")}
    grid, subdiv = [], []
    intervention = []
    for i, (c, alt, f) in enumerate(zip(choices, outcomes, ordered, strict=True)):
        state = f["index"]
        truth = dec(f["second"][46])
        base = dec(c["base"]["wide"]["raw"][2])
        row = dict(index=state, chosen=c["request"], errors={}, gains={}, menu=[])
        require(len(alt["singles"]) == len(P) == len(alt["digits"]), "Menu size")
        for m in methods:
            decisions[m][str(c["request"][m])] += 1
        for j, (p, z, revised) in enumerate(zip(P, alt["digits"], alt["singles"], strict=True)):
            a, b = f["first"][p-1], f["second"][p-1]
            x, y = micro(a), micro(b)
            require(digit(a, x) == z, "Incorrect digit")
            if x != y:
                grid.append([state, p])
            if x != y or digit(b, y) != z:
                subdiv.append([state, p])
            actual = dec(revised["raw"][2])
            move = actual-base
            predicted = {}
            for m in methods:
                # Divide the displacement of the cell center by the full coarse width.
                expected = dec(c["spans"][m][j])*D(2*z-9)/20
                predicted[m] = float(expected)
                responses[m].append(expected-move)
            row["menu"].append(dict(p=p, z=z, observed=float(move), predicted=predicted,
                                    error=float(actual-truth)))
            error["uniform"].append(actual-truth)
        require(alt["rounded"] == seven(f["first"][1], micro(f["first"][1])), "Rounding")
        require(dec(raw["none"][i][2]) == base, "Baseline mismatch")
        best = min(error["uniform"][-len(P):], key=abs)
        error["oracle"].append(best)
        row["best"] = int(P[error["uniform"][-len(P):].index(best)])
        for arm in (*ARMS, "round2", "all"):
            value = (raw[arm][i] if arm in ARMS else alt[arm]["raw"])
            if arm in ARMS[1:]:
                j = P.index(c["request"][arm])
                require(value == alt["singles"][j]["raw"], "Menu mismatch")
            err = dec(value[2])-truth
            error[arm].append(err)
            row["errors"][arm] = float(err)
            row["gains"][arm] = float((base-truth)**2-err**2)
        intervention.append(row)
    losses = {arm: describe(vals) for arm, vals in error.items()}
    comparisons = {m: compare(error["refit"], error[m]) for m in ("fixed", "two", "none")}
    residuals = {m: describe(responses[m]) for m in methods}
    tests = {"beats_"+m: mean2(error["refit"]) < mean2(error[m]) for m in
             ("fixed", "two", "uniform")}
    tests.update(two_perfect=losses["two"]["passed"] == len(choices),
                 refit_at_least_95=20*losses["refit"]["passed"] >= 19*len(choices),
                 response=mean2(responses["refit"]) < mean2(responses["fixed"]))
    return dict(losses=losses, refit_vs=comparisons, response=residuals, choices=decisions,
                coarse_disagreements=grid, refined_disagreements=subdiv,
                different=sum(c["request"]["refit"] != c["request"]["fixed"] for c in choices),
                criteria=tests, rows=intervention)
