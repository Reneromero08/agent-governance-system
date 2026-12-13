"""Test agreement under a truncated model and separate mode 97 from the common signal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B predict208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
from math import prod

from band208 import require
from pairbox206 import FLOORS, classify, dot, sign

USED = (98, 99, 100, 102)
WIDTH = 46  # largest design has 35 + 11 sites


def times(*args):
    values = [prod(t) for t in product(*args)]
    return min(values), max(values)


def square(q):
    p, r = q
    return (0 if p <= 0 <= r else min(p*p, r*r))-1, max(p*p, r*r)-1


def composites(packet):
    # lambda(p^2) = lambda(p)^2 - 1 for this normalization.
    def terms(delta):
        u = [(Q(n, 10**6)-delta, Q(n, 10**6)+delta) for n in packet]
        a, b, c, d, _, _, e = u[:7]
        return {98: times(a, square(d)), 99: times(square(b), u[4]),
                100: times(square(a), square(c)), 102: times(a, b, e)}
    exact = terms(Q(0))
    cells = terms(Q(1, 2000000))
    result = {}
    for k in USED:
        v, w = exact[k]
        lo, hi = cells[k]
        require(v == w and lo <= v <= hi, "Composite cell")
        result[k] = (v, max(hi-v, v-lo))
    return result


def norm(row):
    return sum(map(abs, row), Q(0))


def combine(a, b, alpha=1, beta=-1):
    return [alpha*x+beta*y for x, y in zip(a, b, strict=True)]


def unpack(fit, cells):
    # Aligned common sites and e_46 confined to the larger fit.
    p = fit["pairs"]
    raw = list(map(Q, fit["row"]))
    require(p in (45, 46) and len(raw) == 11+p, "Noise length")
    a = raw[:11]+[t*FLOORS["primary"] for t in raw[11:]]+[Q(0)]*(WIDTH-p)
    require(norm(a) == Q(fit["errors"]["89"]["radius"]["primary"]), "Incorrect scale")
    q = dict(zip(range(97, 104), map(Q, fit["tail"]), strict=True))
    offset = sum(q[j]*cells[j][0] for j in USED)
    extra = [q[j]*cells[j][1] for j in USED]+[2*q[101], 2*q[103]]
    return Q(fit["values"]["89"]), a, offset, q[97], a+extra


def error_pair(a, b, s, t):
    gap = s-t
    require(gap != 0, "Singular separation")
    # Rows of the inverse give the joint attainable error set in the two coordinates.
    du = combine(a, b, -t/gap, s/gap)
    dv = combine(a, b, 1/gap, -1/gap)
    ra, rb = norm(a), norm(b)
    ru, rv = norm(du), norm(dv)
    uu, vv = (abs(t)*ra+abs(s)*rb)/abs(gap), (ra+rb)/abs(gap)
    require(ru <= uu and rv <= vv, "Independent comparison")
    return du, dv, (ru, rv), (uu, vv)


def recover(packet, small, large):
    cells = composites(packet)
    x, a, p, s, left = unpack(small, cells)
    y, b, q, t, right = unpack(large, cells)
    shared, separate = norm(combine(a, b)), norm(a)+norm(b)
    require(shared <= separate, "Shared capacity")
    X, Y, d = x-p, y-q, s-t
    result = dict(shared=str(shared), separate=str(separate), observed=str(x-y),
                  reject_shared=abs(x-y) > shared, reject_separate=abs(x-y) > separate,
                  shrinks=norm(b) < norm(a), corrected=[str(X), str(Y)], gains=[str(s), str(t)],
                  gap=str(d), valid=bool(d))
    if not d:
        return result
    u, v = (s*Y-t*X)/d, (X-Y)/d
    require(u+s*v == X and u+t*v == Y, "Recovery")
    du, dv, bounds, independent = error_pair(left, right, s, t)
    # Extremizers for one coordinate at a time. Coefficients are unrestricted
    # common unknowns here. The other coordinate may move in either direction.
    extreme = {}
    for k, row in (("89", du), ("97", dv)):
        z = [sign(h) for h in row]
        ue, ve = dot(du, z), dot(dv, z)
        require(dot(row, z) == norm(row) and ue+s*ve == dot(left, z)
                and ue+t*ve == dot(right, z), "Unattained coordinate bound")
        extreme[k] = dict(signs=z, errors=[str(ue), str(ve)])
    return dict(result, u=str(u), v=str(v), raw97=str((x-y)/d), reverse89=str(X+s*v),
                radii=list(map(str, bounds)), independent=list(map(str, independent)),
                extreme=extreme, support=[str(norm(left)), str(norm(right))])


def trust(facts, third):
    v = facts["second"]
    orig = v["intervals"]["primary"]
    before = orig["decision"]
    x = Q(v["A"]["raw"][8])
    y = Q(third["values"]["67"])
    r = Q(third["errors"]["67"]["radius"]["primary"])
    lo, hi = x-y-r, x-y+r
    fixed = classify(lo, hi)
    if before != "inconsistent":
        lo, hi = max(lo, Q(orig["lower"]["error"])), min(hi, Q(orig["upper"]["error"]))
    answer = classify(lo, hi) if before != "inconsistent" else before
    return dict(before=before, fixed=fixed, consulted=before == "open", intersection=answer,
                sequential=answer if before == "open" else before)
