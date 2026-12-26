"""E5 corollary. Do all anonymous good-prime products add information?
FRAME: bridge
CARRIER: software_orbit
REPRO: python3 -B products.py --check
CONSTRUCTION INPUTS: anonymous prime columns, their pair columns including squares.
VERIFICATION INPUTS: direct cubic columns, never passed to the constructor.
"""
from itertools import combinations_with_replacement as words
from math import prod
from pathlib import Path
from random import Random
import json
import sys

from bank import check, count, forms, witness


def add(a, b, sign=1):
    return tuple(x+sign*y for x, y in zip(a, b, strict=True))


def singleton(v):
    i, = (j for j, x in enumerate(v) if x)
    return i


def build(first, pairs):
    # Child rows have exactly one observed prime. Reindex them by its symbol.
    n = len(first)
    rows = list(zip(*first, strict=True))
    leaves = [singleton(row) for row in rows if sum(map(bool, row)) == 1]
    check(sorted(leaves) == list(range(n)), "need a complete two-order bank")
    selected = {singleton(row): k for k, row in enumerate(rows)
                if sum(map(bool, row)) == 1}
    lower = [selected[i] for i in range(n)]
    upper = [i for i in range(len(rows)) if i not in lower]

    def child(col):
        return tuple(col[i] for i in lower)

    # Coordinates are per oriented class, fixed by inversion.
    base = [child(c) for c in first]
    w = [c[i] for i, c in enumerate(base)]
    tags = [singleton([c[t] for t in upper]) for c in first]
    scales = [c[upper[j]]//v for c, j, v in zip(first, tags, w, strict=True)]

    def lift(v):
        out = [0]*len(rows)
        for i, x in enumerate(v):
            out[lower[i]] = x
            out[upper[tags[i]]] += x*scales[i]
        return tuple(out)

    squares = [child(pairs[i, i]) for i in range(n)]
    principal, = {singleton(squares[i]) for i in range(n) if w[i] == 2}
    unit = tuple(int(i == principal) for i in range(n))
    check(all(lift(child(c)) == c for c in (*first, *pairs.values())), "parent")
    # Operator i on a basis vector j. Add the unit only at a repeated symbol.
    action = {}
    for (i, j), col in pairs.items():
        a = child(col)
        if i == j:
            a = add(a, unit)
        for s, t in ((i, j), (j, i)):
            check(all(v % w[t] == 0 for v in a), "fractional table")
            action[s, t] = tuple(v//w[t] for v in a)

    def cube(i, j, k):
        p, q, r = (j, k, i) if j == k else (i, j, k)
        v = child(pairs[min(q, r), max(q, r)])
        result = tuple(sum(a*action[p, t][b] for t, a in enumerate(v) if a)
                       for b in range(n))
        bad = lift(result)
        if p == q:
            result = add(result, base[r], -1)
        return lift(result), bad

    # One inverse pair per nontrivial pair of order-three elements.
    check(squares[principal][principal] == 3, "principal multiplicity")
    torsion = 1+2*sum(int(squares[i][i] == 1) for i in range(n))
    return cube, torsion


def source(d, f):
    child_d = d*f*f
    rows = list(forms(d)+forms(child_d))
    qs = [witness(g, child_d)[0] for g in forms(child_d)]
    rng = Random(307+11*f+d)
    rng.shuffle(rows)
    rng.shuffle(qs)

    def read(word):
        n = prod(qs[k] for k in word)
        return tuple(count(g, n) for g in rows)

    ix = range(len(qs))
    first = [read((i,)) for i in ix]
    pairs = {ij: read(ij) for ij in words(ix, 2)}
    cube, torsion = build(first, pairs)
    # Predict every cubic before selecting the small-norm direct checks.
    predictions = {key: cube(*key) for key in words(ix, 3)}
    small = sorted(sorted(ix, key=qs.__getitem__)[:4])
    held = [key for key in words(small, 3)]
    errors = 0
    for key in held:
        got = read(key)
        pred, bad = predictions[key]
        check(got == pred, ("cubic", d, f, key))
        errors += int(got != bad)
    check(errors == 16, "dropping the repeat correction should break all repeats")
    report = dict(D=-d, f=f, symbols=len(ix), rows=len(rows), pairs=len(pairs),
                  cubic_forecasts=len(predictions), cubic_checks=len(held),
                  raw_product_failures=errors, three_torsion=torsion,
                  held_primes=sorted(qs[i] for i in small))
    return report, first, pairs


def compare(a, b, degree):
    # Joint color refinement on rows and symbols. Individualize a remaining
    # symbol if necessary. The final witness is checked on every entry.
    from collections import Counter
    n, nr = len(a[1]), len(a[1][0])
    check((n, nr) == (len(b[1]), len(b[1][0])), "unequal shapes")

    def incidence(record):
        edges = [[] for _ in range(n+nr)]
        for k in range(1, degree+1):
            for key in words(range(n), k):
                col = record[1][key[0]] if k == 1 else record[2][key]
                for j, x in enumerate(col):
                    if not x:
                        continue
                    edges[n+j].append((x, key))
                    for pos, i in enumerate(key):
                        edges[i].append((x, (n+j,)+key[:pos]+key[pos+1:]))
        return edges

    left, right = incidence(a), incidence(b)

    def search(u, v):
        while True:
            codes = {}

            def refine(colors, adj):
                out = []
                for label, edges in zip(colors, adj, strict=True):
                    key = label, tuple(sorted(
                        (x, tuple(sorted(colors[t] for t in ix))) for x, ix in edges))
                    out.append(codes.setdefault(key, len(codes)))
                return out
            uu, vv = refine(u, left), refine(v, right)
            if Counter(uu) != Counter(vv):
                return None
            stable = len(set(u)) == len(set(uu))
            u, v = uu, vv
            if stable:
                break
        if len(codes) == len(u):
            return [v.index(c) for c in u]
        i = min((j for j, c in enumerate(u) if u.count(c) > 1),
                key=lambda j: (j >= n, u.count(u[j]), j))
        for j, c in enumerate(v):
            if c != u[i]:
                continue
            uu, vv = u.copy(), v.copy()
            uu[i] = vv[j] = len(codes)
            sol = search(uu, vv)
            if sol is not None:
                return sol
        return None

    color = [0]*n+[1]*nr
    perm = search(color, color)
    if perm is None:
        return None
    rows = [j-n for j in perm[n:]]
    symbols = perm[:n]
    for k in range(1, degree+1):
        for key in words(range(len(symbols)), k):
            img = tuple(sorted(symbols[i] for i in key))
            src = a[1][key[0]] if k == 1 else a[2][key]
            dst = b[1][img[0]] if k == 1 else b[2][img]
            check(src == tuple(dst[j] for j in rows), "false isomorphism")
    return dict(rows=rows, symbols=symbols)


def run():
    panels = []
    for d in (47, 83, 103, 283):
        a, b = source(d, 5), source(d, 7)
        single = compare(a, b, 1)
        check(single is not None, "degree-one mismatch")
        all_words = compare(a, b, 2)
        if d in (47, 103):
            check(all_words is not None, "order 30")
        if d == 83:
            check(all_words is None, "expected positive control")
        print(-d, a[0]["three_torsion"], b[0]["three_torsion"],
              "all words match" if all_words else "pair difference", flush=True)
        panels.append(dict(banks=[a[0], b[0]], primes=single, all_words=all_words))
    return panels


if __name__ == "__main__":
    results = run()
    out = Path(__file__).with_suffix(".json")
    if sys.argv[1:] == ["--record"]:
        with out.open("x") as f:
            f.write(json.dumps(results, sort_keys=True, separators=(",", ":"))+"\n")
    elif sys.argv[1:] != ["--check"] or json.loads(out.read_text()) != results:
        raise ValueError("product audit drift")
