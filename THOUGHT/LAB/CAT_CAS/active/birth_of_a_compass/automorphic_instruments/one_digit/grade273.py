"""Exact rational grading. The detector gets only six words from each wave.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
from fractions import Fraction as Q
from itertools import product
import json
from flint import arb, ctx
from derive273 import invariants
from peel227 import need, save, mode, lock, encoded

C = 10**18
P = 10**12
T = 10**24
MODES = [(a, b) for a in range(2, 24) for b in range(1, a) if a*a+b*b <= 529]


def terms(poly, c):
    return sum(s*c[tuple(a)]*c[tuple(b)] for s, (a, b) in poly)


def beams(readings, c):
    out = []
    for pair in readings:
        powers = []
        for instructions in pair:
            tape = [c[tuple(a)] for a, _, _ in instructions]
            before = repr(tape).encode("ascii")
            for i, (_, s, b) in enumerate(instructions):
                tape[i] += s*c[tuple(b)]
            powers.append(sum(x*x for x in tape))
            for i, (_, s, b) in reversed(list(enumerate(instructions))):
                tape[i] -= s*c[tuple(b)]
            need(repr(tape).encode("ascii") == before, "dirty tape")
        out.append(powers)
    return out


def signal(pair, true, threshold):
    a, b = pair
    return min(a, b) > 0 and (a-b)*(1 if true > 0 else -1)*T > (a+b)*threshold


def extremes(poly, c, label, d, t):
    # Minimum of signed cross term minus critical energy. Each variable
    # separately concave on its interval. The minimum is at a box corner.
    variables = tuple(tuple(x) for _, word in poly for x in word)
    need(len(set(variables)) == 4, "mixed monomials")
    a, b, e, f = [c[v] for v in variables]
    s = (1 if label > 0 else -1)*poly[0][0]
    need(poly[0][0] == -poly[1][0], "signs")
    def worst(x, y, sign):
        return min(2*sign*T*u*v-t*(u*u+v*v)
                   for u, v in product((x-d, x+d), (y-d, y+d)))
    return worst(a, b, s)+worst(e, f, -s)


def radius(poly, c, label, lo):
    left, right = 0, 8*P
    while right-left > 1:
        d = (left+right)//2
        if extremes(poly, c, label, d*(C//P), lo+1) > 0:
            left = d
        else:
            right = d
    need(extremes(poly, c, label, left*(C//P), lo+1) > 0, "lower budget")
    need(extremes(poly, c, label, right*(C//P), lo) < 0, "upper witness")
    # The log instrument requires a nonzero lower power too. A simultaneous
    # cancellation of both components is impossible through the safe radius.
    (s, (a, b)), (t, (e, f)) = poly
    for gain in (-1, 1):
        gap = max(abs(c[tuple(a)]+gain*s*c[tuple(b)]),
                  abs(c[tuple(e)]+gain*t*c[tuple(f)]))
        # A logarithm of zero also counts as failure. Record the last safe
        # tick if it occurs before a signed-margin witness.
        left = min(left, (gap-1)//(2*(C//P)))
    return left


def run():
    ctx.prec = 192
    z = (arb(24)/1000).tanh()*T
    lo = int(z.lower().floor().unique_fmpz())
    need(lo < z and z < lo+1, "log threshold")
    design = json.loads(lock("design273.json"))
    mask = [tuple(v) for v in design["mask"]]
    modes = [tuple(v) for v in design["modes"]]
    need(not set(modes).intersection(mask) and mask == MODES[:3], "mask")
    qs = design["formulas"]
    readers = design["readings"]
    chain2 = set(tuple(v) for v in next(p for g in design["graphs"] if g["primes"] == design["primes"]
                                      for p in g["relevant"] if mask[-1] in map(tuple, p)))
    rows = [r for name in ("first272", "trials271") for r in json.loads(lock(name+".json"))["rows"]]
    need([r["id"] for r in rows] == list(range(76)), "archive")
    def read(r, v):
        x = Q(r["coefficients"][MODES.index(v)])*C
        need(x.denominator == 1, "stored precision")
        return int(x)
    # Construct the four readings and estimates first, separately from labels.
    prediction = []
    for row in rows:
        c = {v:read(row, v) for v in modes}
        h, x, y = (terms(q, c) for q in qs)
        powers = beams(readers, c)
        need(h > 0 and [u-v for u, v in powers] == [4*x, 4*y], "polarization")
        prediction.append((c, h, x, y, powers))
    results = []
    for i, (row, (c, h, x, y, powers)) in enumerate(zip(rows, prediction, strict=True)):
        r, tx, ty = [read(row, v) for v in mask]
        need(r == C and tx*ty != 0, "truth")
        truth = [tx, ty]
        def score(inputs, threshold=0):
            return [signal(pair, label, threshold) for pair, label in
                    zip(beams(readers, inputs), truth, strict=True)]
        def scale(a, b):
            return {v:z*(b if v in chain2 else a) for v, z in c.items()}
        flipped = scale(1, -1)
        need(score(flipped) == [True, False] and all(abs(c[v]) == abs(flipped[v]) for v in modes),
             "independent sign gauge")
        need(beams(readers, scale(-3, -3)) == [[9*a, 9*b] for a, b in powers], "common gain")
        need(all(score(scale(1, 20))) and all(score(scale(20, 1))), "separate gains")
        shuffled = {v:c[modes[(j+1) % len(modes)]] for j, v in enumerate(modes)}
        safe = [radius(q, c, label, lo) for q, label in zip(qs[1:], truth, strict=True)]
        results.append(dict(id=i, nominal=score(c), paid=score(c, lo+1), safe=safe,
                            gains20=[score(scale(1, 20), lo+1), score(scale(20, 1), lo+1)],
                            cycle=score(shuffled), predictions=[P*x//h, P*y//h],
                            absolute_error_ceil=[-(-C*abs(h-C*C)//(C*C))]+[
                                -(-abs(a*C-b*h)//h) for a, b in zip((x,y), truth, strict=True)],
                            q_floor=[P*abs(a-b)//(a+b) for a,b in powers]))
    # Alter one inward multiplicity. Keep the same polynomial library.
    need(not list(invariants(-1, -2)), "damaged edge retained an invariant")
    counts = {k:sum(all(a[k]) for a in results) for k in ("nominal", "paid", "cycle")}
    counts["gains20"] = [sum(all(a["gains20"][j]) for a in results) for j in (0, 1)]
    print(counts, "min ticks", min((s, a["id"], j) for a in results for j,s in enumerate(a["safe"])))
    return dict(counts=counts, scale=P, error_scale=C, restored=len(rows)*4,
                log_cutoff_floor=lo, cutoff_scale=T, rows=results)


if __name__ == "__main__":
    create = mode()
    save("grade273.json", encoded(run()), create)
