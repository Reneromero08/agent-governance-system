"""Replay the interval law and distinguish a retrospective residual from a certified prior bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B exact204.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import sqrt

from band204 import check, finish, options, pins, require
from theory194 import proof

NAMES = ("eliminate", "same", "error", "extremes", "reversal")
SRC = ("exact204.py", "Sensitivity.lean", "theory194.py", "verify188.py", "score67.py",
       "verify67.py", "forecast67.json", "score67.json", "verify67.json", "grids.json")


def transition(obs):
    def parts(k):
        v = obs[k]["variance"]
        return sum(Q(v[j]) for j in ("rounded", "next67", "higher")), Q(v["floor"])
    v, f = parts("fixed")
    u, g = parts("worst")
    if obs["fixed"]["fit"]["pair"] == obs["worst"]["fit"]["pair"]:
        require((v, f) == (u, g), "Equal designs")
        return None
    d, s = u-v, f-g
    require(0 < d < s, "Expected preference reversal")
    t = d/s
    require(v+t*f == u+t*g, "Incorrect crossover")
    return dict(variance_multiplier=str(t), floor_multiplier=sqrt(t))


def endpoints(x, y, a, b, A, B):
    require(b != a and A >= 0 and B >= 0, "Unbounded or invalid input")
    z = (y-x)/(b-a)
    # Construct two admissible worlds attaining equality with the same two observations.
    for sign in (-1, 1):
        u = z+sign*(A+B)/(b-a)
        w = x-a*u-sign*A
        require(x-w-a*u == sign*A and y-w-b*u == -sign*B, "Sharpness")
    return z, (A+B)/abs(b-a)


def analyze(d, w, u):
    x, y = (Q(d[j]["fit"]["raw"][7]) for j in ("A", "B"))
    a, b = (Q(d[j]["response"][1]) for j in ("A", "B"))
    e, f = x-w-a*u, y-w-b*u
    z, radius = endpoints(x, y, a, b, abs(e), abs(f))
    require((b-a)*(z-u) == f-e and abs(z-u) <= radius, "Signed identity")
    require(Q(d["contrast"]) == Q(float(float(y-x)/float(b-a))), "Float evaluation")
    require((abs(z-u) <= Q(1,10)) == (abs(Q(d["contrast"])-u) <= Q(1,10)), "Rounding changed test")
    return dict(spacing=str(b-a), allowance=float(abs(b-a)/10), error=float(z-u),
                drift=float(abs(z-Q(d["contrast"]))), radius=float(radius),
                within=abs(z-u) <= Q(1,10), bounds_sufficient=radius <= Q(1,10))


def run(write):
    src = pins(*SRC)
    law = proof("Sensitivity", NAMES)
    forecasts = {t["packet"]: t for t in check("forecast67.json")["rows"]}
    grids = {t["index"]: t for t in check("grids.json")["rows"]}
    audit = check("verify67.json")
    require(not audit["faults"], "Supplemental reference failed")
    direct = {t["index"]: t["values"]["project"] for t in audit["rows"]}
    rows = []
    for t in check("score67.json")["rows"]:
        i = t["index"]
        q = forecasts[t["packet"]]
        w = Q(grids[i]["second"]["primes"]["61"])
        state = analyze(q["difference"], w, Q(direct[i]))
        rows.append(dict(index=i, diagnostic=q["diagnostic"], cross=transition(q["original"]), **state))
    panel = [t for t in rows if not t["diagnostic"]]
    counts = {k: sum(t[k] for t in panel) for k in ("within", "bounds_sufficient")}
    counts["reversals"] = sum(t["cross"] is not None for t in panel)
    print("Exact", counts, "maximum drift", max(t["drift"] for t in rows))
    finish("exact.json", src, write, law=law, counts=counts, rows=rows,
           scope="Conditional interval in Lean. Radii use actual residual magnitudes after seeing references.")


if __name__ == "__main__":
    run(options(__doc__).write)
