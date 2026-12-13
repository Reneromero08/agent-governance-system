"""Independently replay the convex certificates and run the seven Lean theorems through FormalGen.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations

from band200 import TARGETS, check, finish, options, pins, require
from sites198 import SPACINGS
from theory194 import proof

NAMES = ("pair", "loss", "excess", "combine", "hull", "improves", "contrast")


def dot(u, v):
    return sum(x*y for x, y in zip(u, v, strict=True))


def point(vectors, weights):
    require(sum(weights.values()) == 1 and min(weights.values()) > 0, "Simplex")
    return [sum(vectors[h][i]*c for h, c in weights.items()) for i in range(14)]


def check_one(case, cert, key):
    vec = {t["step"]: tuple(map(Q, t["directions"][key])) for t in case["records"]}
    require(tuple(vec) == SPACINGS and all(len(a) == 14 for a in vec.values()), "Directions")
    w = {int(h): Q(v) for h, v in cert["weights"].items()}
    p = point(vec, w)
    d = dot(p, p)
    gaps = {h: dot(v, p)-d for h, v in vec.items()}
    require(min(gaps.values()) >= 0 and all(gaps[h] == 0 for h in w) and float(d) == cert["risk"],
            "Convex certificate failed")
    picks = case["choices"]
    j, k = picks["pair"][key]["steps"][0], picks["pair"][key]["steps"][-1]
    t = Q(picks["pair"][key]["t"])
    u = Q(picks["independent"][key]["t"])
    require(picks["independent"][key]["steps"] == picks["pair"][key]["steps"], "Independent control")
    q = point(vec, {j: 1-t, k: t} if j != k else {j: Q(1)})
    q2 = dot(q, q)
    if j != k:
        a, b, c = dot(vec[j], vec[j]), dot(vec[k], vec[k]), dot(vec[j], vec[k])
        require((a+b)*u == a and (a+b-2*c)*t == a-c, "Pair stationarity")
        indep = point(vec, {j: 1-u, k: u})
        require((dot(indep, indep)-q2)*(a+b)**2*(a+b-2*c) == c*c*(b-a)**2, "Excess identity")
    else:
        require(t == u == 0, "Singleton")
    for h, l in combinations(SPACINGS, 2):
        a, b = dot(vec[h], vec[h]), dot(vec[l], vec[l])
        c = dot(vec[h], vec[l])
        require(q2 <= min(a, b) and (c >= min(a, b) or
                q2*(a+b-2*c) <= a*b-c*c), "Suboptimal pair")
    violations = [h for h, v in vec.items() if dot(q, v) < q2]
    require(violations == cert["violations"] and bool(violations) == (d < q2) == cert["strict"]
            and float(q2) == cert["pair"] and d <= q2, "Hull improvement criterion")
    return dict(active=len(w), equalities=sum(x == 0 for x in gaps.values()), improved=d < q2)


def run(write):
    src = pins("verify200.py", "Blend.lean", "theory194.py", "verify188.py", "budget192.py",
               "choices.json", "hull.json", "HULL200.md", "sites198.py")
    receipt = proof("Blend", NAMES)
    results = []
    for x, c in zip(check("choices.json")["rows"], check("hull.json")["rows"], strict=True):
        require(x["valid"] == bool(c), "Abstention changed")
        if c:
            results.append({k: check_one(x, c[k], k) for k in TARGETS})
        else:
            results.append(None)
    n = sum(bool(t) for t in results)*len(TARGETS)
    print(receipt["status"], n, "certificates", 28*n, "segments", 8*n, "vertex inequalities")
    finish("verification.json", src, write, proof=receipt, rows=results, certificates=n,
           scope="Exact rational arithmetic for stored directions. Linear-risk model only.")


if __name__ == "__main__":
    run(options(__doc__).write)
