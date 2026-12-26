"""Grade blind decisions independently by prime incidence and direct counts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from collections import Counter, defaultdict
from math import log, pi, fsum
from pathlib import Path
import cmath
import json
import sys

from heat import (HERE, CASES, MIX, acquire, encode, divisors, factors, groups,
                  forms, mass, weights, check)
from bank import count
from audit import ancestor, lattice


def one_prime(a, q, e, chi):
    # Coefficients indexed by the dilation, derived from primitive sublattices.
    poly = defaultdict(float)
    for j in range(e):
        for k, b in enumerate((1, -a, chi)):
            poly[q**(2*j+k)] += b*q**j
    poly[q**(2*e)] += (q-chi)*q**(e-1)
    return poly


def arithmetic(d, f, u):
    poly = {1: 1}
    eigen = True
    for p, e in Counter(factors(f)).items():
        vals = [count(g, p) for g in forms(d)]
        a = sum(x*y for x, y in zip(vals, MIX[u], strict=True))
        chi = pow((-d) % p, (p-1)//2, p)
        check(chi in (1, p-1), "ramified")
        chi = 1 if chi == 1 else -1
        if u == "P" and any(vals[1:]):
            eigen = False
        terms = one_prime(a, p, e, chi)
        poly = {i*j: x*y for i, x in poly.items() for j, y in terms.items()}
    check(sorted(poly) == divisors(f*f), "span")
    return eigen, poly


def independent(d, f):
    source = forms(d)
    for j, group in enumerate(groups(d, f)):
        match = {}
        for g in forms(d*f*f):
            if ancestor(g, f) == source[j]:
                match[g] = mass(g)//mass(source[j])
        check(match == group, "covering weights")
    # Enumerate vectors in a box rather than using heat integrals.
    indices = sorted(set(range(1, 129)).union(divisors(f*f)))
    def trace(k, name):
        terms = [(w, lattice(g, f*f if f*f > 128 else 128))
                 for g, w in weights(d, k, name).items()]
        return {n: fsum(w*arr[n] for w, arr in terms) for n in indices}
    parent = {u: trace(1, u) for u in MIX}
    child = {v: trace(f, v) for v in (*MIX, "single")}
    cases = {}
    for u in parent:
        eigen, poly = arithmetic(d, f, u)
        pred = {n: fsum(b*parent[u][n//i] for i, b in poly.items() if n % i == 0)
                for n in indices}
        for v in child:
            mismatches = [n for n in indices if abs(pred[n]-child[v][n]) > 1e-9]
            correct = eigen and u == v
            check(correct == (not mismatches), (d, f, u, v, "arithmetic control"))
            cases[u, v] = (correct, poly, mismatches[0] if mismatches else None)
    return cases, len(indices)


def score(data):
    expected = [(d, f, u, v) for d, f in CASES for u in MIX for v in (*MIX, "single")]
    check([tuple(x) for x, _ in data["cases"]] == expected, "coverage")
    truth = {}
    total = 0
    for d, f in CASES:
        truth[d, f], n = independent(d, f)
        total += n*20
    results = []
    for (d, f, u, v), outcomes in data["cases"]:
        valid, poly, miss = truth[d, f][u, v]
        ref = cmath.exp(-1j*pi*log(f)/log(35))
        review = {}
        for level, row in outcomes.items():
            op = row["op"]
            phase = row["phase"]
            hit = row["answers"]["energy"] == f
            verdict = bool(op and op["admitted"])
            err = None
            if valid and hit and verdict:
                err = max(abs(poly[i]-c) for i, c in zip(
                    op["support"], op["coefficients"], strict=True))
            review[level] = dict(correct_scale=hit, admitted=verdict, matches=valid == verdict,
                phase_error=abs(complex(*phase)-ref) if phase is not None else None,
                coefficient_error=err)
        results.append(dict(d=d, f=f, u=u, v=v, relation=valid, mismatch=miss, review=review))
    totals = {}
    for k in ("full", "rounded"):
        readings = [r["review"][k] for r in results]
        answers = [pair[k] for _, pair in data["cases"]]
        errors = [r["coefficient_error"] for r in readings if r["coefficient_error"] is not None]
        phases = [r["phase_error"] for r in readings if r["phase_error"] is not None]
        totals[k] = dict(
            hits={m: sum(a["answers"][m] == r["f"] for a, r in zip(answers, results, strict=True))
                  for m in answers[0]["answers"]},
            true_positive=sum(r["relation"] and r["review"][k]["admitted"] for r in results),
            false_positive=sum(not r["relation"] and r["review"][k]["admitted"] for r in results),
            relation_hits=sum(a["matches"] for a in readings),
            worst_coefficient_error=max(errors, default=None),
            worst_phase_error=max(phases, default=None),
            worst_scale_error=max(abs(a["ratio"]-r["f"])
                                  for a, r in zip(answers, results, strict=True)))
    return dict(totals=totals, true_relations=sum(r["relation"] for r in results),
                direct_coefficient_checks=total, grades=results)


def main():
    arg, = sys.argv[1:]
    if arg not in ("--record", "--check"):
        raise ValueError(arg)
    path, results = HERE/"observations.json", HERE/"results.json"
    packet = acquire()
    print("readings", packet["cost"], "filter", packet["rule"], flush=True)
    if arg == "--record":
        with path.open("x") as fp:
            fp.write(encode(packet)+"\n")
    else:
        check(encode(packet) == path.read_text().strip(), "source or decision drift")
    scored = score(packet)
    print("labels", scored["true_relations"], "checks", scored["direct_coefficient_checks"])
    print(scored["totals"])
    if arg == "--record":
        with results.open("x") as fp:
            fp.write(encode(scored)+"\n")
    else:
        check(encode(scored) == results.read_text().strip(), "score drift")


if __name__ == "__main__":
    main()
