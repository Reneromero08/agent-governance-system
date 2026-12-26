"""Construct independent lattice values and full-vertex heat measurements.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import json
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import sys
import numpy as np

from access import HERE, count, forms, check
from learner import read
from proof import prove, I, root
sys.path.insert(0, str(HERE.parent/"echo"))
from spatial import rows
from panel import catos, invert, derivative

SCALE = 2**48


def word(x):
    y = SCALE*x + I.mpf(1)/2
    low = I.floor(y) if hasattr(I, "floor") else None
    if low is None:
        # Avoid rounding toward zero on a negative score.
        y += 1 << 66
        check(y > 0 and int(y.a) == int(y.b), "uncertain cell")
        return int(y.a)-(1 << 66)
    check(int(low.a) == int(low.b), "uncertain cell")
    return int(low.a)


def agree(a, b):
    check(0 in a-b and (a-b).delta < I.mpf("1e-20"), ("mismatch", a, b))


def gas(e, binding, coords, oracle):
    d = e["spec"]
    n = len(binding)
    h = 2*n-1
    values = [[] for _ in binding]
    costs = []
    for j in [None]+coords:
        primes = [] if j is None else [e["moves"][j]]
        v, cost = rows(d, range(n), primes)
        costs.append(cost)
        for i, phase in enumerate(binding):
            values[i].append(v[0]+sum(2*root(h, t)*a for a, t in zip(v[1:], phase[1:])))
    odds = range(1, 512, 2)
    alt = invert(derivative(oracle, d), odds)
    gaps = [j for j, a in zip(odds, alt) if a != count(forms(d)[0], j)]
    # Retain the failed all-inert-fields-visible assertion as a reported outcome.
    # The first off-axis parent value is c. The 511 window may end before c.
    c = (d+1)//4
    visible = c <= 511 and c % 2 == 1
    check(alt == [count((1, 0, d), j) for j in odds], ("CatOS vs lattice", d))
    check(bool(gaps) == visible and (not gaps or gaps[0] == c), ("odd window", d))
    direct = count(forms(d)[0], c)-count((1, 0, d), c)
    check(direct == 2, "first off-axis term")
    return values, dict(catalog_rows=sum(x["rows"] for x in costs),
                        lines=sum(x["index_lines"] for x in costs),
                        odd_gaps=len(gaps), first_gap=next(iter(gaps), None),
                        legacy_window_pass=(not gaps) == (d % 8 == 7),
                        off_axis=[c, direct])


def diffuse(e, binding, coords):
    dims = e["spec"]
    bits = sum(dims)
    sites = range(2**bits)
    masks = [sum(((1 << k)-1) << sum(dims[:j]) for j, k in enumerate(idx))
             for idx in binding]
    psi = np.array([[(-1)**((x & m).bit_count()) for x in sites] for m in masks],
                   dtype=np.int64)
    # Heat at t=log(2)/2. Each bit stays with prob. 3/4 and flips with 1/4.
    kernel = np.array([[3**(bits-(x ^ y).bit_count()) for x in sites] for y in sites],
                      dtype=np.int64)
    evolved = psi @ kernel
    result = [[] for _ in masks]
    for j in [None]+coords:
        disps = [0]
        if j is not None:
            axis, step = e["moves"][j]
            disps = [a << sum(dims[:axis]) for a in range(1 << dims[axis])
                     if a.bit_count() == step]
        overlap = psi @ sum(evolved[:, [x ^ s for x in sites]] for s in disps).T
        check(np.array_equal(overlap, np.diag(np.diag(overlap))), "cross terms")
        for row, val in zip(result, np.diag(overlap), strict=True):
            row.append(I.mpf(int(val))/(len(sites)*4**bits))
    return result, dict(vertices=len(sites), heat_entries=kernel.size)


def transport(e, coords, raw):
    out = []
    for j, z in zip(coords, raw[1:], strict=True):
        t = z/raw[0]
        if isinstance(e["spec"], int):
            p = e["moves"][j]
            t = p*p*(1+Q(1, p**3)-t) if isinstance(t, Q) else p*p*(1+I.mpf(1)/p**3-t)
        out.append(t)
    return out


def solve(e, oracle):
    X, binding, special, stats, margin = prove(e)
    sel, naive = e["selected"], e["identify"]
    coords = sorted(set(sel+naive))
    arith = isinstance(e["spec"], int)
    if arith:
        values, cost = gas(e, binding, coords, oracle)
        radius = 32*max(e["moves"][j] for j in sel)**2+2
        denominator = 32
    else:
        values, cost = diffuse(e, binding, coords)
        radius = 1280
        denominator = 129
    check(margin*SCALE > 2*radius*denominator, "precision promise")
    for i, raw in enumerate(values):
        for j, y in zip(coords, transport(e, coords, raw)):
            agree(y, X[i][j].real())
    centers = [[word(row[j].real()) for j in sel] for row in X]
    records = []
    def measure(raw, label):
        selected = [raw[0]] + [raw[coords.index(j)+1] for j in sel]
        words = [word(x) for x in selected]
        answer = [round(t*SCALE) for t in transport(e, sel, [Q(w, SCALE) for w in words])]
        modes = read(centers, answer, radius)
        check(modes == (label if len(label) == 1 else []), ("wrong", label, modes))
        records.append([label, words, modes])
    n = len(X)
    for i in range(n):
        measure(values[i], [i])
    for i, k in combinations(range(n), 2):
        a, b = values[i], values[k]
        check(min(a[0].a, b[0].a)*denominator >= (a[0]+b[0]).b, "mixture floor")
        measure([(x+y)/(2 if arith else 1) for x, y in zip(a, b)], [i, k])
    example = None
    if special is not None:
        c, weights = special
        i = c["row"]
        true = values[i]
        indices = c["support"]
        # Actual original wave weights. For a walk these are squared amplitudes.
        coeff = [w*true[0]/values[k][0] for w, k in zip(weights, indices)]
        rival = [sum(t*values[k][j] for t, k in zip(coeff, indices))
                 for j in range(len(true))]
        agree(rival[0], true[0])
        for j in naive:
            agree(rival[coords.index(j)+1], true[coords.index(j)+1])
        score = transport(e, coords, rival)
        diff = max(abs(score[coords.index(j)]-X[i][j].real()).a for j in sel)
        check(diff*SCALE > 2*radius, "rival unresolved")
        measure(rival, indices)
        example = dict(pure=i, support=indices,
                       effective=["%.10g" % float(w.mid) for w in weights],
                       original=["%.10g" % float(w.mid) for w in coeff],
                       displaced="%.10g" % float(diff),
                       common=[word(true[0])]+[word(true[coords.index(j)+1]) for j in naive])
    print(e["spec"], "cases", len(records), "margin", stats["margin"],
          "cost", cost, flush=True)
    return dict(spec=e["spec"], binding=binding, audit=stats, source=cost, radius=radius,
                alias=example, centers=centers, records=records)


if __name__ == "__main__":
    forecast = json.loads((HERE/"forecast.json").read_text())
    oracle = catos(511)
    panels = [solve(e, oracle) for e in forecast]
    txt = json.dumps(panels, separators=(",", ":"))+"\n"
    path = HERE/"sealed.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(txt)
    elif sys.argv[1:] != ["--check"] or path.read_text() != txt:
        raise ValueError("signal audit drift")
