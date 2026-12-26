"""Identify the information in an exact sequence of future trust projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability
"""
from fractions import Fraction as F
from math import comb, factorial

import sympy as sp

from trust_source import HOME, check, digest, read, seal, source_hashes
from memory_trust import restore

A = tuple(F(i, 20) for i in range(21))
U = [F(1, 21)]*21
PIN = "3d42f76cac613baa822b480e9b41369a9003051aeace8fcdb2736b468cf41ea2"


def moment(w, k):
    return sum(p*x**k for p, x in zip(w, A, strict=True))


def apply(w, ratio):
    check(ratio > 0, "Only positive evidence")
    tilted = [p*(1+(ratio-1)*a) for p, a in zip(w, A, strict=True)]
    total = sum(tilted)
    return [(31*p/total+F(1, 21))/32 for p in tilted]


def responses(w, ratios):
    out = [moment(w, 1)]
    for r in ratios:
        w = apply(w, r)
        out.append(moment(w, 1))
    return out


def recover(outputs, ratios):
    # Reconstruct the moment table one diagonal at a time.
    check(len(outputs) == 20 and len(ratios) == 19, "Require twenty priors")
    check(all(r > 0 and r != 1 for r in ratios), "Uninformative step")
    moments = [F(1), outputs[0]]
    column = outputs
    for k in range(1, 20):
        neutral = moment(U, k)
        column = [((32*column[t+1]-neutral)*(1+(r-1)*outputs[t])/31-column[t])/(r-1)
                  for t, r in enumerate(ratios[:len(column)-1])]
        moments.append(column[0])
    # Lagrange cardinal polynomials at the 21 distinct nodes.
    weights = []
    for i, a in enumerate(A):
        poly = [F(1)]
        for j, b in enumerate(A):
            if j != i:
                poly = [(x-b*y)/(a-b) for x, y in zip([F(0)]+poly, poly+[F(0)])]
        weights.append(sum(x*m for x, m in zip(poly, moments, strict=True)))
    check(sum(weights) == 1 and min(weights) >= 0, "No probability law")
    return weights


def parity(bit):
    return [F(1, 672) + (F(31*comb(20, i), 32*2**19) if i % 2 == bit else 0)
            for i in range(21)]


def tangent():
    # Differentiate the unnormalized sequence with respect to its 20
    # ratios at (3,...,3). No floating point rank decisions.
    v = sp.ones(21, 1)
    x = sp.diag(*range(21))
    share = 651*sp.eye(21)+sp.ones(21, 21)
    tilt = share*(20*sp.eye(21)+2*x)
    for _ in range(20):
        v = (tilt*v).row_join(share*x*v[:, 0])
    det = int(v.det(method="domain-ge"))
    check(det % 1000003 == 361887, "Lost a tangent direction")
    return v, det


def run(write=False):
    check(digest("handoff.json") == PIN, "Handoff lock")
    saved = restore((HOME/"trust.holo").read_bytes(), read("handoff.json")["hashes"]["trust.holo"])
    exact = [F(float(x)) for x in saved]
    initial = [p/sum(exact) for p in exact]
    left, right = parity(0), parity(1)
    for w in (left, right):
        check(min(w) > 0 and sum(w) == 1, "Probability mass")
    check(all(moment(left, k) == moment(right, k) for k in range(20)), "Early distinction")
    gap = moment(left, 20)-moment(right, 20)
    check(gap == F(31*factorial(20), 32*2**19*20**20), "Twentieth moment")
    ratios = [F(3)]*19
    a, b = [responses(w, ratios) for w in (left, right)]
    check(a[:19] == b[:19] and a[19] > b[19], "Wrong horizon")
    check(responses(left, [F(1)]*30) == responses(right, [F(1)]*30), "Neutral distinction")
    varying = [F(3, 2) if i % 2 else F(2, 5) for i in range(19)]
    states = [left, right, U, initial]
    for w in states:
        for future in (ratios, varying):
            check(recover(responses(w, future), future) == w, "Inexact reconstruction")
    _, det = tangent()
    result = dict(hashes=source_hashes(HOME, ["handoff.json", "continuation.py"]),
                  coordinates=21, initial_sum=1, readouts=20, updates=19,
                  agreeing_prefix=19, l1_distance=str(sum(abs(p-q) for p, q in zip(left, right))),
                  moment_gap=str(gap), projection_gap=str(a[19]-b[19]),
                  gap_decimal=f"{float(a[19]-b[19]):.12e}",
                  ratio="3", varying=["2/5", "3/2"], exact_roundtrips=2*len(states),
                  tangent_determinant_mod_1000003=det % 1000003,
                  scope="Exact arithmetic. Inputs are formal positive ratios, not sensor claims.")
    seal("continuation.json", result, write)
    print("Continuation", digest("continuation.json"), result["gap_decimal"], flush=True)
    return result


if __name__ == "__main__":
    run()
