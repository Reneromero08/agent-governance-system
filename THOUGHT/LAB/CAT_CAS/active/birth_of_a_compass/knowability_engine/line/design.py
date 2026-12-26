"""Choose a new prime query using only the spatial actions of the bank.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: the three discriminants and ceiling in PLAN.md.
VERIFICATION INPUTS: none. No measured character values or mixture weights.
"""
from fractions import Fraction as Q
from functools import lru_cache
import json
from math import gcd
from pathlib import Path
import sys
from flint import arb as R, ctx

HERE = Path(__file__).resolve().parent
for sub in ("companion", "conductor"):
    sys.path.insert(0, str(HERE.parent/sub))
from bank import check, count, prime, forms
from derive import reduce_form

ctx.prec = 224
ctx.threads = 1
BANK = (18199, 8599, 42223)
HEIGHTS = (Q(5, 4), Q(5, 2), Q(5))
EXTRA = Q(15, 4)


@lru_cache(None)
def cycle(d):
    check(prime(d) and d%24 == 7, "field")
    fs = forms(d)
    def neighbors(f):
        a, b, c = f
        lines = [(4*a, 2*b, c), (a, 2*b, 4*c), (a+b+c, 2*b+4*c, 4*c)]
        return sorted(reduce_form(*(v//2 for v in row)) for row in lines if gcd(*row) == 2)
    seq = [fs[0]]
    while len(seq) < len(fs):
        step = set(neighbors(seq[-1]))-set(seq)
        check(len(step) == 1, "folded step")
        seq.append(step.pop())
    h = 2*len(seq)-1
    def point(k):
        return seq[min(k%h, -k%h)]
    for j, f in enumerate(seq):
        check(neighbors(f) == sorted([point(j-1), point(j+1)]), "cycle")
    check(set(seq) == set(fs), "missing class")
    return tuple(seq)


@lru_cache(None)
def eigen(h, k):
    return 2*(2*R.pi()*(k%h)/h).cos()


@lru_cache(None)
def interval(h, site):
    if site == -1 or site == -2:
        return (R(-site-1),)*2
    col = [eigen(h, site*j) for j in range(1, h//2+1)]
    return min(col), max(col)


def label(d, p):
    if d == p:
        return -2
    if p != 2 and pow(-d, (p-1)//2, p) == p-1:
        return -1
    return next(i for i, f in enumerate(cycle(d)) if count(f, p))


def design():
    sizes = [2*len(cycle(d))-1 for d in BANK]
    tested = 0
    for p in range(2, 65536):
        if not prime(p):
            continue
        tested += 1
        sites = [label(d, p) for d in BANK]
        rows = [interval(h, i) for h, i in zip(sizes, sites)]
        lo, hi = rows[0]
        bot, top = min(r[0] for r in rows[1:]), max(r[1] for r in rows[1:])
        if hi < bot or top < lo:
            return dict(prime=p, tested=tested, sizes=sizes, sites=sites,
                        intervals=[[float(x), float(y)] for x, y in rows],
                        gap=float(max(bot-hi, lo-top)))
        # Exact rational cases, or nontrivial odd cycles containing both signs.
        check(lo <= top and bot <= hi, (p, "uncertain overlap"))
    return dict(prime=None, tested=tested, sizes=sizes)


def receipt(file, data):
    path = HERE/file
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(text)
    else:
        check(sys.argv[1:] == ["--check"] and path.read_text() == text, file)


if __name__ == "__main__":
    f = design()
    print(f)
    receipt("forecast.json", f)
