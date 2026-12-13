"""Check the local linear algebra, numerical tangent ranks and analytic majorants.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B verify198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import factorial

from band198 import check, finish, options, pins, require
from fold196 import PI_HIGH, PI_LOW, envelope, exp_minus, factors, sqrt_up
from theory194 import proof

NAMES = ("square", "sharp", "attainable", "ambiguous", "resolution", "omitted")


def geometry(row):
    j, b = [list(map(Q, row[k])) for k in ("direction", "mode")]
    require(len(j) == len(b) == 9, "Direction shape")
    A, B = (sum(u*u for u in col) for col in (j, b))
    C = sum(u*v for u, v in zip(j, b, strict=True))
    G = A*B-C*C
    minors = [(j[i]*b[k]-j[k]*b[i])**2 for i in range(9) for k in range(i)]
    require(G == sum(minors) and G >= 0, "Gram identity")
    if not G:
        return dict(independent=False, A=float(A), B=float(B))
    t = -C/B
    require(sum((x+t*y)**2 for x, y in zip(j, b, strict=True)) == G/B, "Sharp displacement")
    return dict(independent=True, cosine2=float(C*C/(A*B)), squared_inflation=float(A*B/G),
                remaining=float(G/B), shift_per_unit=float(C/A),
                largest_minor2=float(max(minors)))


def extend(n, d, a, limit):
    # Recover the one-value error before passing to a quotient.
    _, old = envelope(n, d, a)
    e = old/(2+old)
    # e^(2d) is at most 1 / odd Taylor lower sum for e^(-2d).
    low = sum((-2*d)**j/factorial(j) for j in range(20))
    require(0 < low < 1, "Extension multiplier")
    e /= low
    require(e < 1 and 2*e < limit*(1-e), "Fold extension")
    return dict(bound=float(2*e/(1-e)), certified_below=str(limit))


def mode(h, d, limit):
    # Bound |37 y^(3/2) exp(pi*r/2) K_ir(74*pi*y)| for log y >= -h.
    require(0 <= h < 1 and 0 < d < 1, "Taylor region")
    y = 1-h+h*h/2-h**3/6
    sin_low = sum((-1)**j*d**(2*j+1)/factorial(2*j+1) for j in range(4))
    t = 74*PI_LOW*y*sin_low
    require(t > 1 and t > 200*d, "Monotone envelope")
    bound = 37*sqrt_up(PI_HIGH/(2*t))*exp_minus(t-200*d)
    require(bound < limit, "Mode envelope")
    return dict(log_radius=str(h), shift=str(d), bound=float(bound), certified_below=str(limit))


def run(write):
    src = pins("verify198.py", "Separation.lean", "theory194.py", "verify188.py", "budget192.py",
               "FOLD196.md", "fold196.py", "Fold.lean", "warnings.json")
    theorem = proof("Separation", NAMES)
    previous = proof("Fold", ("charge", "ratio"))
    norms = factors()
    extension = {str(n): extend(n, Q(d, 100), Q(a, 100), limit)
                 for n, d, a, limit in [(37,55,328,Q(55,10**8)), (41,69,399,Q(22,10**14)),
                                         (48,85,471,Q(1,10**25))]}
    modes = [mode(Q(h,100), Q(d,100), lim) for h,d,lim in
             [(8,37,Q(146,1000)), (4,46,Q(37,10000)), (0,55,Q(44,10**6))]]
    rows = [geometry(row) for row in check("warnings.json")["rows"]]
    print(theorem["status"], extension, modes, sum(t["independent"] for t in rows))
    finish("verification.json", src, write, proof=theorem, fold=previous, norms=norms,
           folded=extension, modes=modes, rows=rows,
           scope="Lean over rationals. Tangent tests on stored binary64 entries. Analytic assumptions on paper.")


if __name__ == "__main__":
    run(options(__doc__).write)
