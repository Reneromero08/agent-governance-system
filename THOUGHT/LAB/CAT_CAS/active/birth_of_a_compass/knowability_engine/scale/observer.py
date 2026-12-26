"""Only inputs are two rectangle lessons or pairs of fixed-width real traces.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: unlabeled heat readings, shared scale, cap and frozen grammar.
VERIFICATION INPUTS: none. No evaluator, form list, tags or class coefficients.
"""
from itertools import product
from math import gcd, log, pi
import json
import sys

import numpy as np

CAP = 35
GRID = np.arange(-144, 49) * (log(2)/8)
FREQ = np.arange(25)/4
PROBE = pi/(2*log(CAP))


def learn(lessons):
    initial = [row[48:104:8] for row in lessons]
    for length in range(1, 5):
        found = []
        for a in product(range(-4, 5), repeat=length):
            if a[0] <= 0 or not a[-1] or gcd(*a) != 1:
                continue
            err = max(abs(sum(x*y for x, y in zip(a, row[i:i+length], strict=True)))
                      for i in range(4) for row in initial)
            if err <= 1e-7:
                found.append((a, err))
        if found:
            (a, err), = found
            if length < 2 or a[-1] < 0:
                raise ValueError("unbalanced taps")
            alpha = log(a[-1]/a[0])/((length-1)*log(2))
            coeffs = [c*2**(-j*alpha) for j, c in enumerate(a)]
            if not np.allclose(coeffs, coeffs[::-1], rtol=0, atol=1e-12):
                raise ValueError("no reflection")
            power = next(k for k in (1, 2) if all(x**k >= 0 for x in (-1, 1)))
            return dict(taps=list(a), weight=alpha, power=power, lesson_error=err)
    raise ValueError("no short filter")


def center(x, weights):
    return float(x@weights/weights.sum())


def prep(samples, rule):
    a = rule["taps"]
    pad = 4*(len(a)-1)
    y = np.asarray(samples, dtype=float)
    if y.shape != GRID.shape or not np.all(np.isfinite(y)):
        raise ValueError("trace shape")
    x = GRID[pad:len(y)-pad]
    h = sum(c*y[8*j:8*j+len(x)] for j, c in enumerate(a))*np.exp(rule["weight"]*x)
    scale = np.linalg.norm(h)
    if not scale:
        raise ValueError("zero trace")
    u = np.exp(1j*PROBE*x)@h
    return dict(energy=center(x, h**rule["power"]), absolute=center(x, abs(h)),
                raw=center(GRID, (np.exp(rule["weight"]*GRID)*y)**2),
                density=float(y[0]), phase=u/abs(u) if abs(u) >= 1e-10*scale else None,
                spectrum=np.exp(1j*np.outer(FREQ, x))@h)


def nearest(q):
    return int(round(q)) if np.isfinite(q) and .5 < q < CAP+.5 else None


def stack(z):
    return np.concatenate((z.real, z.imag))


def relation(a, b, f, alpha):
    ns = [n for n in range(1, f*f+1) if f*f % n == 0]
    mat = a[:, None]*np.exp(-1j*np.outer(FREQ, np.log(ns)))
    x, _, rank, sv = np.linalg.lstsq(stack(mat[::2]), stack(b[::2]), rcond=None)
    diff = mat@x-b
    def ratio(v):
        norm = np.linalg.norm(b[v::2])
        if not norm:
            raise ValueError("degenerate frequency subset")
        return float(np.linalg.norm(diff[v::2])/norm)
    fit, test = ratio(0), ratio(1)
    allow = bool(rank == len(ns) and max(fit, test) <= 1e-7)
    return dict(admitted=allow, fit=fit, test=test, rank=int(rank),
                condition=float(sv[0]/sv[-1]), support=ns,
                coefficients=(x*np.asarray(ns)**alpha).tolist() if allow else None)


def predict(u, v, rule):
    raw = {m: float(np.exp(u[m]-v[m])) for m in ("energy", "absolute", "raw")}
    answers = {m: nearest(x) for m, x in raw.items()}
    answers["density"] = (nearest(u["density"]/v["density"])
                          if abs(v["density"]) > 1e-10 else None)
    angles = None
    answers["phase"] = None
    if u["phase"] is not None and v["phase"] is not None:
        z = (v["phase"]/u["phase"])**2
        answers["phase"] = int(np.argmin(abs(
            z-np.exp(-2j*PROBE*np.log(np.arange(1, CAP+1)))))+1)
        angles = [float(z.real), float(z.imag)]
    f = answers["energy"]
    op = relation(u["spectrum"], v["spectrum"], f, rule["weight"]) if f else None
    return dict(answers=answers, ratio=raw["energy"], phase=angles, op=op)


def solve(record):
    r = record["rule"]
    def read(dtype):
        u, v = [prep(np.asarray(row, dtype=dtype), r) for row in record["pair"]]
        return predict(u, v, r)
    return dict(full=read(np.float64), rounded=read(np.float32))


if __name__ == "__main__":
    for line in sys.stdin:
        data = json.loads(line)
        out = learn(data["lessons"]) if "lessons" in data else solve(data)
        print(json.dumps(out, allow_nan=False), flush=True)
