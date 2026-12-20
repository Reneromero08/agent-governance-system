"""Precompute the possible updates without seeing any hidden state.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from fractions import Fraction
from math import comb
import reader81 as old

BITS = range(8)
FAIL = (0, 1, 3)  # 2*target change + guard change
MASKS = [m for m in range(256) if 1 <= m.bit_count() <= 4]


def models(rows, j, independent):
    x, origin = rows[0]
    terms = []
    for m in ([255] if independent else MASKS):
        cells = {}
        for z, y in rows:
            v = y[j] ^ origin[j]
            if cells.setdefault(z & m, v) != v:
                break
        else:
            # Common denominator 280 * 2^n. Predictions are doubled.
            w = (280 // comb(8, m.bit_count())) << (len(rows)-len(cells))
            q = [2*cells.get((x ^ (1 << b)) & m, 0.5) for b in BITS]
            terms.append((w, list(map(int, q))))
    return terms or [(1, [1]*8)]


def joint(terms, a, want):
    # For distinct switches, projected cells coincide only if both
    # are the observed origin. Unknown cells are conditionally independent.
    mass = [[0]*8 for _ in range(2)]
    for w, q in terms:
        for b, v in enumerate(q):
            if b == a:
                continue
            z = w * (v if want else 2-v)
            mass[0][b] += (2-q[a])*z
            mass[1][b] += q[a]*z
    return mass


def plans(rows, table, independent=False):
    f = old.features(rows)
    terms = [models(rows, j, independent) for j in range(6)]
    cache = {}

    def distribution(j, a, want):
        key = j, a, want
        if key not in cache:
            cache[key] = joint(terms[j], a, want)
        return cache[key]

    for t, g in old.PAIRS:
        scores = [Fraction(*table.get(k, [1, 2])) for k in old.keys(f,t,g,"full")]
        a, runner = sorted(BITS, key=scores.__getitem__, reverse=True)[:2]
        options = [b for b in BITS if b != a]
        u, v = distribution(t,a,1), distribution(g,a,0)
        # J[h,b] proportional to P(first pattern h AND fallback b succeeds).
        J = [{b:u[h//2][b]*v[h%2][b] for b in options} for h in range(4)]
        static = max(options, key=lambda b:sum(row[b] for row in J))
        binary = max(options, key=lambda b:sum(J[h][b] for h in FAIL))
        def possible(j, change):
            return any(q[a] != 2*(1-change) for _,q in terms[j])
        feasible = {h for h in FAIL if possible(t,h//2) and possible(g,h%2)}
        if not feasible:
            binary = static
        detail = {h:max(options, key=J[h].get) if h in feasible else static
                  for h in FAIL}
        gap = sum(J[h][detail[h]] - J[h][binary] for h in FAIL)
        scale = 16 * sum(w for w,_ in terms[t]) * sum(w for w,_ in terms[g])
        yield t, g, a, runner, static, binary, detail, Fraction(gap, scale)
