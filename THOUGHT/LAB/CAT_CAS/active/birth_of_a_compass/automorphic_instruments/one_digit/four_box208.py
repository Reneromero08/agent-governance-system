"""Separate four weights and compute each conditional support exactly from the stored response rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B four208.py predict --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band208 import require
from missing208 import composites, norm, square, times
from pairbox206 import FLOORS, dot, sign

TARGETS = (89, 97, 101, 103)
NUISANCE = (107, 109, 113)
COMPOSITE = tuple(n for n in range(97, 114) if n not in TARGETS+NUISANCE)
MAX = 52


def composite_cells(packet, anchor):
    def expand(rounded):
        def cell(c, r):
            d = r if rounded else Q(0)
            return c-d, c+d
        def minus(x, y):
            return x[0]-y[1], x[1]-y[0]
        a, b, c, d, e, f, g = (cell(Q(t, 10**6), Q(1, 2000000)) for t in packet[:7])
        h, i = cell(Q(anchor[0]), Q(1, 100)), cell(Q(anchor[5]), Q(1, 1000))
        a2 = square(a)
        a3 = minus(times(a, a2), a)
        a4 = minus(times(a, a3), a2)
        b2 = square(b)
        b3 = minus(times(b, b2), b)
        return {98: times(a, square(d)), 99: times(b2, e), 100: times(a2, square(c)),
                102: times(a, b, g), 104: times(a3, f), 105: times(b, c, d), 106: times(a, i),
                108: times(a2, b3), 110: times(a, c, e), 111: times(b, h), 112: times(a4, d)}
    point, box = expand(False), expand(True)
    require(tuple(box) == COMPOSITE, "Omitted composite")
    out = {}
    for n in COMPOSITE:
        x, y = point[n]
        a, b = box[n]
        require(x == y and a <= x <= b, "Invalid enclosure")
        out[n] = x, max(x-a, b-x)
    require({n: out[n] for n in (98, 99, 100, 102)} == composites(packet), "Prior cells")
    return out


def unpack(fit, cells):
    steps = fit["pairs"]
    row = list(map(Q, fit["row"]))
    require(45 <= steps <= MAX and len(row) == 11+steps, "Pair count")
    noise = row[:11]+[FLOORS["primary"]*v for v in row[11:]]+[Q(0)]*(MAX-steps)
    t = dict(zip(range(97, 114), map(Q, fit["tail"]), strict=True))
    design = [Q(1), *(t[k] for k in TARGETS[1:])]
    offset = sum(t[k]*cells[k][0] for k in COMPOSITE)
    noise.extend(t[k]*cells[k][1] for k in COMPOSITE)
    noise.extend(2*t[k] for k in NUISANCE)
    require(len(noise) == 77, "Columns")
    return design, Q(fit["value"])-offset, noise, Q(fit["value"])


def mix(coefficients, rows):
    return [dot(coefficients, col) for col in zip(*rows, strict=True)]


def inverse(matrix):
    n = len(matrix)
    eye = [[Q(i == j) for j in range(n)] for i in range(n)]
    a = [list(map(Q, v))+w for v, w in zip(matrix, eye, strict=True)]
    for j in range(n):
        pivot = max(range(j, n), key=lambda i: abs(a[i][j]))
        if not a[pivot][j]:
            return None
        a[j], a[pivot] = a[pivot], a[j]
        a[j] = [v/a[j][j] for v in a[j]]
        for k in range(n):
            if k != j:
                a[k] = [v-a[k][j]*u for v, u in zip(a[k], a[j], strict=True)]
    out = [r[n:] for r in a]
    require([mix(v, matrix) for v in out] == eye == [mix(v, out) for v in matrix], "Inverse error")
    return out


def estimate(readings):
    m, y, e, raw = zip(*readings, strict=True)
    inv = inverse(m)
    if inv is None:
        return None, None
    points = [dot(a, y) for a in inv]
    baseline = [dot(a, raw) for a in inv]
    bounds = [mix(a, e) for a in inv]
    require(tuple(dot(a, points) for a in m) == y and [mix(a, bounds) for a in m] == list(e),
            "Wrong response")
    for j, row in enumerate(bounds):
        z = list(map(sign, row))
        errors = [dot(a, z) for a in bounds]
        require(errors[j] == norm(row) and [dot(a, errors) for a in m] == [dot(a, z) for a in e],
                "Support not attained")
    result = {str(k): dict(point=str(x), radius=str(norm(err)), raw=str(r))
              for k, x, r, err in zip(TARGETS, points, baseline, bounds, strict=True)}
    return result, bounds


def fifth(reading, fit, bounds):
    if fit is None:
        return None
    m, y, e, _ = reading
    pred = [Q(fit[str(k)]["point"]) for k in TARGETS]
    residual = y-dot(m, pred)
    diff = [a-b for a, b in zip(e, mix(m, bounds), strict=True)]
    r = norm(diff)
    sep = norm(e)+sum(abs(c)*norm(a) for c, a in zip(m, bounds, strict=True))
    require(r <= sep, "Triangle")
    # The 107 column includes the factor two used to form the unit box.
    gain = diff[-3]/2
    extra = None
    if gain:
        extra = dict(point=str(residual/gain), radius=str((r-2*abs(gain))/abs(gain)))
    return dict(residual=str(residual), shared=str(r), separate=str(sep), inside=abs(residual) <= r,
                halved=2*r < sep, omitted=str(residual+m[-1]*pred[-1]),
                reverse=str(residual+2*m[-1]*pred[-1]), gain=str(gain), next107=extra)
