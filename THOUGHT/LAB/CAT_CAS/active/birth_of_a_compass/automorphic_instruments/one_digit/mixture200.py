"""Select a convex pair with exact comparisons on the stored sensitivity rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B forecast200.py choose --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations

from band200 import ARMS, TARGETS, require
from sites198 import choose


def dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def variance(A, B, C, t):
    return (1-t)**2*A + 2*t*(1-t)*C + t*t*B


def optimal(rows):
    """Minimize over the union of segments. Duplicates collapse to singletons."""
    labels = sorted(rows)
    norms = {h: dot(rows[h], rows[h]) for h in labels}
    candidates = [(v, 1, (h,), Q(0)) for h, v in norms.items()]
    for j, k in combinations(labels, 2):
        A, B, C = norms[j], norms[k], dot(rows[j], rows[k])
        if C < min(A, B):
            t = (A-C)/(A+B-2*C)
            score = (A*B-C*C)/(A+B-2*C)
            require(0 < t < 1 and 0 <= score < min(A, B), "Pair formula")
            candidates.append((score, 2, (j, k), t))
    score, _, support, t = min(candidates)
    if len(support) == 1:
        return support, t, t
    j, k = support
    return support, t, norms[j]/(norms[j]+norms[k])


def plan(records):
    adaptive = choose(records)
    out = {arm: {} for arm in ARMS}
    for key, fixed in zip(TARGETS, (15, 25), strict=True):
        rows = {v["step"]: tuple(map(Q, v["directions"][key])) for v in records}

        def choice(support, t=Q(0)):
            a, b = rows[support[0]], rows[support[-1]]
            v = [(1-t)*x+t*y for x, y in zip(a, b, strict=True)]
            return dict(steps=list(support), t=str(t), risk2=float(dot(v, v)))

        support, t, independent = optimal(rows)
        out["anchor"][key] = choice([20])
        out["fixed"][key] = choice([fixed])
        out["adaptive"][key] = choice([adaptive[key]])
        out["pair"][key] = choice(support, t)
        out["independent"][key] = choice(support, independent)
    return out


def value(record, values):
    j, k = record["steps"][0], record["steps"][-1]
    t = Q(record["t"])
    return float((1-t)*Q(values[j]) + t*Q(values[k]))


def hidden(records, weights):
    """Use differences of projected weight fits to isolate two additional primes."""
    v = {r["step"]: list(map(Q, r["directions"]["w"])) for r in records}

    def difference(h):
        return [v[h][j]-v[25][j] for j in (11, 12)] + [Q(weights[h])-Q(weights[25])]

    a, b, x = difference(35)
    c, d, y = difference(40)
    det = a*d-b*c
    single = float(y/c) if c else None
    both = [float((d*x-b*y)/det), float((a*y-c*x)/det)] if det else None
    return dict(single=single, both=both, slope=float(c), determinant=float(det))
