"""Check when a single cancellation attains the minimax bound and what remains hidden.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B dominance206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from random import Random
from statistics import median
import subprocess

from band206 import check, finish, options, pins, require
from pairbox206 import CUT, FLOORS, dot, sign, vector
from test_206 import vertices
from theory194 import proof
from verify188 import find_lean_binary

NAMES = ("capNonneg", "unit", "realize", "splitFree", "bounded", "negate", "force",
         "upper", "lower", "both", "recover", "minimax", "oppositeBound", "blend")
SRC = ("dominance206.py", "Dominance.lean", "test_206.py", "pairbox206.py", "verify188.py",
       "theory194.py", "forecast206.py", "predictions.json", "geometry.json")


def rule(a, g, t, d):
    c = [q-t*w for q, w in zip(a, g, strict=True)]
    bias = sum(sign(x)*y for x, y in zip(c, g, strict=True))
    cap = sum((abs(y) for x, y in zip(c, g, strict=True) if not x), Q(0))
    radius = sum(map(abs, c))
    return radius, bias, cap, abs(d)+abs(bias) <= cap


def synthetic():
    # Exhaust the vertices of each section of a small random box, including
    # repeated slopes, zero columns, and differences at the range boundary.
    rng = Random(72067)
    counts = {"sharp": 0, "slack": 0}
    for i in range(200):
        size = 1+i%5
        a, b = [[Q(rng.randrange(-2, 3)) for _ in range(size)] for _ in range(2)]
        g = [x-y for x, y in zip(a, b, strict=True)]
        d = sum(map(abs, g))*Q(rng.randint(-5, 5), 5)
        values = vertices(a, b, d)
        candidates = {Q(0), Q(1), *(x/y for x, y in zip(a, g, strict=True) if y)}
        for t in candidates:
            r, h, k, ok = rule(a, g, t, d)
            upper, lower = max(values) == t*d+r, min(values) == t*d-r
            require(upper == (abs(d-h) <= k) and lower == (abs(d+h) <= k)
                    and ok == (upper and lower), "Wrong endpoint condition")
            counts["sharp" if ok else "slack"] += 1
    # g=(1,1), a=(1,2), d=1. The residual for t=1 is z_2 in [0,1].
    v = vertices([Q(1), Q(2)], [Q(0), Q(1)], Q(1))
    require((min(v), max(v)) == (1, 2), "Clipping example")
    return counts


def hidden(a, b, g, x, y, j):
    # The unknown coefficient has scale 2 in the stored unit box.
    d = x-y
    rest = sum(map(abs, g))-abs(g[j])
    center = 2*d/g[j]
    half = 2*rest/abs(g[j])
    lo = max(Q(-2), center-half)
    hi = min(Q(2), center+half)
    require(lo <= hi, "No feasible hidden value")
    for v in (lo, hi):
        residual = d-g[j]*v/2
        f = residual/rest if rest else Q(0)
        z = [v/2 if i == j else f*sign(q) for i, q in enumerate(g)]
        require(max(map(abs, z)) <= 1 and x-dot(a, z) == y-dot(b, z), "Hidden endpoint")
    return lo, hi


def one(fit, f, key):
    a, b = (vector(fit[s], f) for s in ("A", "B"))
    x, y = (Q(fit[s]["raw"][8]) for s in ("A", "B"))
    g = [u-v for u, v in zip(a, b, strict=True)]
    d, j = x-y, 11
    require(g[j] and 2*d/g[j] == Q(fit["hidden71"]), "71 response")
    t = a[j]/g[j]
    r, h, k, ok = rule(a, g, t, d)
    record = fit["intervals"][key]
    lo, hi = (Q(record[s]["error"]) for s in ("lower", "upper"))
    require((hi == t*d+r) == (abs(d-h) <= k) and (lo == t*d-r) == (abs(d+h) <= k), "Edges")
    require(ok == ((lo, hi) == (t*d-r, t*d+r)) and x-t*d == Q(fit["corrected"]), "Center")
    left, right = hidden(a, b, g, x, y, j)
    parts = [2*abs(u/g[j]) for u in g]
    chunks = dict(rounding=sum(parts[:11]), next73=parts[12], later=sum(parts[13:16]), floor=sum(parts[16:]))
    strong = abs(d)+sum(abs(u) for i, u in enumerate(g) if i != j) <= abs(g[j])
    return dict(sharp=ok, sufficient=strong, same=Q(record["midpoint"]) == Q(fit["corrected"]),
                slope=str(t), bias=str(h), capacity=str(k), fraction=float((abs(d)+abs(h))/k),
                radius67=str((hi-lo)/2), interval71=[str(left), str(right)],
                radius71=str((right-left)/2), parts={s: str(v) for s, v in chunks.items()})


def summarize(rows, key):
    items = [(row["index"], row[key]) for row in rows]
    def span(v):
        return [float(min(v)), float(median(v)), float(max(v))]
    def radii(p):
        return [(i, Q(w["radius"+p])) for i, w in items]
    return dict(sharp=sum(w["sharp"] for _, w in items), sufficient=sum(w["sufficient"] for _, w in items),
                same=sum(w["same"] for _, w in items), fraction=span([w["fraction"] for _, w in items]),
                radius67=span([v for _, v in radii("67")]), radius71=span([v for _, v in radii("71")]),
                outside67=sorted(i for i, v in radii("67") if v > CUT),
                within71=sorted(i for i, v in radii("71") if v <= Q(1, 10)),
                parts={s: span([Q(w["parts"][s]) for _, w in items]) for s in items[0][1]["parts"]})


def run(write):
    src = pins(*SRC)
    version = subprocess.check_output([find_lean_binary(), "--version"], text=True).strip()
    require("version 4.35.0," in version, "Lean version")
    lean = proof("Dominance", NAMES)
    counts = synthetic()
    prior = check("predictions.json")["details"]
    rows = []
    for i, (entry, ref) in enumerate(zip(prior, check("geometry.json")["rows"], strict=True)):
        require(ref["packet"] == i, "Packet assignment")
        fit = entry["estimates"]["second"]
        row = {k: one(fit, f, k) for k, f in FLOORS.items()}
        rows.append(dict(packet=i, index=ref["index"], **row))
    results = {k: summarize(rows, k) for k in FLOORS}
    print(lean["status"], counts, results["primary"])
    finish("dominance.json", src, write, lean=lean, version=version, synthetic=counts, rows=rows,
           results=results, scope="Retrospective geometry of pairs. Bounds apply in the saved "
           "linear box with unknown unrestricted 67 and scaled 71 in [-2,2].")


if __name__ == "__main__":
    run(options(__doc__).write)
