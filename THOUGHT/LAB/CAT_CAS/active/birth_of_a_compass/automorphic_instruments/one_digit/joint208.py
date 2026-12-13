"""Measure the least common error scale for each pair of numerical reference weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B joint208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
from statistics import median

from band208 import check, finish, options, pins, require
from grade206 import SIDES3
from missing208 import composites, error_pair, unpack
from pairbox206 import dot, sign
from score198 import align

SRC = ("joint208.py", "Tail.lean", "missing208.py", "pairbox206.py", "grade206.py", "score198.py",
       "eleven.json", "extension.json", "catalogue.json", "high.json", "grid208.py")


def polygon(u, v):
    # Every generator supplies a normal to a supporting line.
    cols = tuple(zip(u, v, strict=True))
    require(bool(cols), "No columns")
    base = []
    for i, (x, y) in enumerate(cols):
        if not (x or y):
            continue
        line = [x*b-y*a for a, b in cols]
        width = sum(map(abs, line), Q(0))
        require(width, "Singular image")
        base.append((i, width, tuple(map(sign, line))))
    require(bool(base), "Zero image")
    area = 2*sum(t[1] for t in base)
    fraction = area/(4*sum(map(abs, u))*sum(map(abs, v)))
    require(0 < fraction <= 1, "Invalid area")
    return cols, base, fraction


def scale(poly, x, y):
    cols, base, _ = poly
    def lower(t):
        i, width, _ = t
        p, q = cols[i]
        return abs(p*y-q*x)/width
    i, width, signs = chosen = max(base, key=lower)
    p, q = cols[i]
    oriented = (p*y-q*x)/width
    level = lower(chosen)
    # Nonparallel columns saturate. The parallel ones fill a bounded line segment.
    z = [oriented*h for h in signs]
    axis = 0 if p else 1
    weights = [c[axis] for c in cols]
    free = sum(abs(w) for w, s in zip(weights, signs, strict=True) if not s)
    amount = ((x, y)[axis]-dot(weights, z))/free
    for j, k in enumerate(signs):
        if not k:
            z[j] = amount*sign(weights[j])
    require(max(map(abs, z)) == level and dot([a for a, b in cols], z) == x
            and dot([b for a, b in cols], z) == y, "Infeasible upper witness")
    require(abs(p*y-q*x) == level*width, "Unattained lower bound")
    return level, dict(normal=i, signed=str(oriented), parallel=str(amount))


def panel():
    packets = check("eleven.json")["packets"]
    order = align(check("catalogue.json")["forms"], packets, 11)
    high = {v["index"]: v for v in check("high.json")["rows"]}
    rows = []
    for packet, f, ext in zip(packets, order, check("extension.json")["rows"], strict=True):
        i = f["index"]
        require(ext and ext["repair"]["valid"], "Paired diagnostic needs a full panel")
        cells = composites(packet)
        l, h = [unpack(ext["fits"][k], cells) for k in ("10", "11")]
        du, dv, radii, _ = error_pair(l[4], h[4], l[3], h[3])
        d = ext["repair"]
        require(tuple(map(Q, d["radii"])) == radii, "Marginal radii")
        shape = polygon(du, dv)
        readings = high[i]
        values = {k: (readings[k] if k == "project" else readings[k]["primes"]) for k in SIDES3}
        xu, xv = Q(d["u"]), Q(d["v"])
        raw = {k: (xu-Q(t["89"]), xv-Q(t["97"])) for k, t in values.items()}
        levels, witnesses, flips = {}, {}, {}
        for k, (x, y) in raw.items():
            level, witness = scale(shape, x, y)
            levels[k], witnesses[k] = level, witness
            flips[k] = scale(shape, x, -y)[0]
            require(level >= max(abs(x)/radii[0], abs(y)/radii[1]), "Marginal bound")
        # Check every point in the bounding rectangle by convexity. Never mix states.
        ux, vx = zip(*raw.values(), strict=True)
        corners = [scale(shape, x, y)[0] for x, y in product((min(ux), max(ux)), (min(vx), max(vx)))]
        require(max(corners) >= max(levels.values()), "Rectangle")
        rows.append(dict(index=i, area_fraction=float(shape[2]), witnesses=witnesses,
                         common={k: float(v) for k, v in levels.items()},
                         flipped={k: float(v) for k, v in flips.items()},
                         all_pairs=max(levels.values()) <= 1, whole_rectangle=max(corners) <= 1,
                         corner=float(max(corners)), flipped_all=max(flips.values()) <= 1,
                         marginal=max(max(map(abs, ux))/radii[0], max(map(abs, vx))/radii[1]) <= 1,
                         rectangular_max=float(max(max(map(abs, ux))/radii[0], max(map(abs, vx))/radii[1]))))
    return rows


def run(write):
    src = pins(*SRC)
    rows = panel()
    failures = {k: sorted(t["index"] for t in rows if not t[k])
                for k in ("marginal", "all_pairs", "whole_rectangle", "flipped_all")}
    def stats(fn):
        v = list(map(fn, rows))
        return [min(v), median(v), max(v)]
    summary = dict(area=stats(lambda r: r["area_fraction"]), joint=stats(lambda r: max(r["common"].values())),
                   corner=stats(lambda r: r["corner"]), marginal=stats(lambda r: r["rectangular_max"]),
                   flipped=stats(lambda r: max(r["flipped"].values())))
    print("Post-panel common-error audit", failures, summary)
    finish("joint.json", src, write, rows=rows, failures=failures, ranges=summary,
           scope="Exploratory after marginal scores. Conditional on a shared linear box. The sign reversal "
           "is an artificial perturbation preserving every marginal absolute error.")


if __name__ == "__main__":
    run(options(__doc__).write)
