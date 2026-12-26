"""Grade the sealed instrument by character identity and lattice counts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import combinations
import json
import sys

from instrument import A, decide, forecast, HERE
from spatial import generate, as_iv, I, check, forms
from bank import count, prime
from panel import catos, derivative, invert


def tone(h, j):
    return 2*I.cos(2*I.pi*j/h)


def same(x, y, label):
    check(0 in x-y and (x-y).delta < I.mpf("1e-22"), (label, x, y))


def blind_two(h, p, b, first, second):
    if first <= 1:
        return "open"
    effective = p*p*(as_iv(A(p))-I.mpf([second-1, second+1])/I.mpf([first-1, first+1]))
    return ("open" if any(0 in effective-tone(h, k) for k in range(h//2+1))
            else "multiple")


def digit(x, b):
    y = x*2**b + I.mpf("0.5")
    check(x > 0 and int(y.a) == int(y.b), ("uncertain reading", x))
    return int(y.a)


def average(xs, weights):
    return sum(x*as_iv(w) for x, w in zip(xs, weights, strict=True))


def examples(h):
    n = h//2+1
    for size in (1, 2):
        for ix in combinations(range(n), size):
            yield "+".join(map(str, ix)), [Q(int(i in ix), size) for i in range(n)]
    yield "principal", [Q(1, h)] + [Q(2, h)]*(n-1)
    yield "trace", [Q(0)] + [Q(1, n-1)]*(n-1)


def control(oracle, e):
    d, p, h = (e[k] for k in ("d", "p", "h"))
    table = forms(d)
    a = table[e["wheel"][1]]
    direct = [q for q in range(p+1, 158) if prime(q) and d % q and count(a, q)]
    check(e["pass_list"] == direct, ("action mismatch", d))
    check(not any(count(g, e["inert"]) for g in table), "flat control")
    i, j = e["reversed_pair"]
    k = next(k for k, idx in enumerate(e["wheel"]) if count(table[idx], e["wrong"]))
    check(tone(h, i) > tone(h, j) and tone(h, i*k) < tone(h, j*k), "inversion")
    odds = range(1, 512, 2)
    reg = invert(derivative(oracle, d), odds)
    mismatches = [n for n, value in zip(odds, reg, strict=True) if value != count(table[0], n)]
    check(bool(mismatches) == (d == 251), ("odd control", d))
    return dict(odd_misses=len(mismatches), first_odd_miss=next(iter(mismatches), None))


def grade(e, oracle):
    d, h, p, q, r, B = (e[k] for k in ("d", "h", "p", "q", "inert", "bits"))
    stats = control(oracle, e)
    chars, cost = generate(e)
    table = [forms(d)[i] for i in e["wheel"]]
    coefficients = []
    for j, (x, u, z, v, w, t) in enumerate(chars):
        P, R = [as_iv(A(a))-tone(h, j)/(a*a) for a in (p, q)]
        for left, right in [(u, P*x), (v, R*x), (z, P*R*x),
                            (w, as_iv(A(r))*x), (t, as_iv(A(r))*P*x)]:
            same(left, right, (d, j))
        coef = [count(table[0], n)+sum(tone(h, j*k)*count(g, n)
                                      for k, g in enumerate(table[1:], 1))
                for n in [p, p*p]]
        same(coef[0], tone(h, j), "coefficient")
        same(coef[1], tone(h, j)**2-1, "recurrence")
        coefficients.append(coef)
    stages = [2, 8, 16, 24, B]
    buckets = {b: {} for b in stages}
    counts = {b: {str(i): Counter() for i in (2, 3, 4)} for b in stages}
    results = []
    lower = as_iv(Q(e["lower"]))
    smallest = None
    for name, weights in examples(h):
        truth = "one" if sum(bool(w) for w in weights) == 1 else "multiple"
        check(sum(weights) == 1 and min(w for w in weights if w) >= Q(1, h), "promise")
        x, u, z, v, w, t = [average(col, weights) for col in zip(*chars)]
        a, aa = [average(col, weights) for col in zip(*coefficients)]
        direct = aa+1-a*a
        check((0 in direct if truth == "one" else direct > 0), "direct detector")
        same(x*t, w*u, "inert blind")
        same(v, as_iv(A(q))*x - as_iv(Q(p*p, q*q))*(as_iv(A(p))*x-u), "fourth")
        tilt = [as_iv(f)*v0[0] for f, v0 in zip(weights, chars, strict=True)]
        var = sum(tilt[i]*tilt[j]*(tone(h, i)-tone(h, j))**2
                  for i, j in combinations(range(len(tilt)), 2))
        same((x*z-u*v)*(p*q)**2, var, "variance")
        gap = (x*z-u*v)/(x+u+v+z)
        if truth == "multiple":
            check(gap > lower, "floor")
            smallest = min(smallest or 1, float(gap.a))
        trial = dict(name=name, truth=truth, words=[], outcomes=[])
        for b in stages:
            words = tuple(digit(val, b) for val in [x, u, z, v])
            outcomes = [blind_two(h, p, b, *words[:2]), decide(h, p, q, b, words[:3]),
                        decide(h, p, q, b, words)]
            for index, decision in enumerate(outcomes, 2):
                check(decision in [truth, "open"], ("false", d, name, b, index, decision))
                check(index == 2 or b != B or decision == truth, ("miss", d, name, b, index))
                counts[b][str(index)][decision] += 1
            buckets[b].setdefault(words[:3], {})[truth] = name
            trial["words"].append(words)
            trial["outcomes"].append(outcomes)
        results.append(trial)
    ties = [[b, key, val] for b, group in buckets.items() for key, val in group.items()
            if len(val) == 2]
    return dict(d=d, stages=stages, counts=counts, mixed_packets=ties,
                min_distance_diagnostic="%.7g" % smallest, catos=stats, costs=cost, cases=results)


def run():
    data = json.loads((HERE/"forecast.json").read_text())
    check(forecast() == data, "forecast drift")
    oracle = catos(511)
    out = []
    for e in data:
        panel = grade(e, oracle)
        print(e["d"], len(panel["cases"]), "cases", "ties", len(panel["mixed_packets"]),
              "bits", e["bits"], "distance", panel["min_distance_diagnostic"], flush=True)
        out.append(panel)
    check(any(p["mixed_packets"] for p in out), "no common packet")
    return dict(forecast_sha256=sha256((HERE/"forecast.json").read_bytes()).hexdigest(), panels=out)


if __name__ == "__main__":
    encoded = json.dumps(run(), separators=(",", ":"))+"\n"
    path = HERE/"results.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(encoded)
    elif sys.argv[1:] != ["--check"] or path.read_text() != encoded:
        raise ValueError("diagnostic drift")
