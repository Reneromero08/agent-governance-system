"""Search actual field aliases and separate their possible reflection slopes.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: discriminant cap for rivals only, Euler envelope and reflection family.
VERIFICATION INPUTS: none. No series, amplitude or measured word is available here.
"""
from fractions import Fraction as Q
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"conductor"))
from bank import check, count, forms, mass, prime


def fields():
    out = {h: [] for h in (5, 7, 11, 13)}
    for d in range(23, 4100, 4):
        if prime(d):
            h = sum(map(mass, forms(d)))
            if h in out:
                out[h].append(d)
    return out


def candidates(h, ds):
    for p in range(3, 104, 2):
        if not prime(p):
            continue
        rows = {}
        for d in ds:
            fs = forms(d)[1:]
            if d == p or not any(count(g, p) for g in fs):
                continue
            square = next(g for g in fs if count(g, p*p))
            a = 0
            if d % 8 == 7:
                z = next(g for g in fs if count(g, 2))
                a = next(i for i in range(1, h//2+1) if count(z, p**i))
            rows[d] = square, a
        if len(rows) < 4:
            continue
        for q in range(3, 504, 2):
            if q == p or not prime(q):
                continue
            valid = [(d, a) for d, (g, a) in rows.items() if d != q and count(g, q)]
            for i, (t, a) in enumerate(valid):
                if a:
                    continue
                for (x, j), (y, k) in combinations(valid[:i], 2):
                    if j*k and (4*j < h) != (4*k < h):
                        for z, ell in valid[i+1:]:
                            yield (max(p, q), p, q, (t, a), (x, j), (y, k), (z, ell))


def bound(j):
    # |a(k)| <= k, sum from k=2 bounded by leading term plus integral.
    return (1+Q(2, j-2))/2**(j-1)


def gap(t, m, n):
    lo, hi = Q(t-1, t), Q(t+1, t)
    b, c = bound(m), bound(n)
    below = (1-lo**n)/(1-lo**m)*(1+c)/(1-b)
    above = (hi**n-1)/(hi**m-1)*(1-c)/(1+b)
    if below < above:
        margin = (1-lo**m)*(1-b)*(above-below)/2
        return dict(m=m, n=n, below=str(below), above=str(above),
                    slope=str((above+below)/2), margin=str(margin))


def select(t, doubling=False):
    for n in range(4, 49):
        for m in range(3, n):
            if not doubling or n == 2*m:
                result = gap(t, m, n)
                if result:
                    return result
    raise ValueError("temperature budget exhausted")


def design():
    out = []
    for h, ds in fields().items():
        found = sorted(candidates(h, ds))
        row = dict(h=h, fields=len(ds), candidates=len(found))
        if found:
            _, p, q, *modes = found[0]
            t = modes[0][0]
            row.update(p=p, q=q, modes=modes, forecast=select(t),
                       doubling=select(t, True), positive_rivals=["keep_m", "keep_n"])
        out.append(row)
    return out


def receipt(name, data):
    path = HERE/name
    payload = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(payload)
    else:
        check(sys.argv[1:] == ["--check"] and path.read_text() == payload, name)


if __name__ == "__main__":
    panel = design()
    receipt("forecast.json", panel)
    for case in panel:
        print(case["h"], case["candidates"], case.get("modes"))
        if "forecast" in case:
            for key in ("forecast", "doubling"):
                f = case[key]
                print(key, f["m"], f["n"], float(Q(f["slope"])), float(Q(f["margin"])))
