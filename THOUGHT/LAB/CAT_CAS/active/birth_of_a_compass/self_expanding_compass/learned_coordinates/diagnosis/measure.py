"""Reopen the committed banks and audit every legal subset independently of the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, predict which coordinate changes help the reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite binary response panels, software only
"""
from shared import check
from panels import LOOPS, device
from evaluation import judge, tests
from geometry import import_memory
from ledger import WIDTH, ident, span
from loop import worker


def census(case, row):
    # Scorer only. Traverse all nonempty subsets in Gray code order. Neither
    # the latent signal masks nor the oracle output enters the fitted rule.
    d = device(case)
    n = len(d.wires)
    union = previous = signal = noise = 0
    stable = []
    for k in range(1, 1 << n):
        mask = k ^ (k >> 1)
        a, b = d.wires[(previous ^ mask).bit_length()-1]
        signal ^= a
        noise ^= b
        previous = mask
        if not noise:
            stable.append((mask, signal))
            union |= mask
    x = row["x"]
    check(len(stable)+1 == 1 << x["capacity"] and union.bit_count() == x["removable"],
          "Omission test disagrees with exhaustive enumeration")
    response = [b for _, b in d.wires]
    for i in range(n):
        same = span(response[:i]+response[i+1:]) == n-x["capacity"]
        check(same == bool(union & (1 << i)), "Wrong removable button")
    widths = sorted(m.bit_count() for m, _ in stable)
    if case["kind"] in LOOPS:
        expected = dict(short=4, twin=4, edge=8, long=case["size"])[case["kind"]]
        check(widths == [expected], "Wrong single relation")
    # For each held-out x, y=x XOR delta ranges over the other seven
    # preparations tied under the public observation.
    tied = [j for j in range(1, 16) if all((p & j).bit_count() % 2 == 0 for p in d.public)]
    def ceiling(signals):
        return 4*sum(any((a & j).bit_count() % 2 for a in signals) for j in tied)
    allowed = [a for m, a in stable if m.bit_count() <= WIDTH]
    return dict(subsets=(1 << n)-1, shortest=widths[0] if widths else None,
                support=union, stable=len(stable), legal=len(allowed), bounded=ceiling(allowed),
                unrestricted=ceiling([a for _, a in stable]))


def evaluate(cases, raw, key, limits):
    episodes = import_memory(raw, key)
    devices = [device(c) for c in cases]
    queries, truth = zip(*(tests(d, ep) for d, ep in zip(devices, episodes, strict=True)), strict=True)
    answers = worker(dict(geometry=raw.decode(), pin=key, queries=queries))
    rows = []
    for case, d, ep, hidden, response, limit in zip(cases, devices, episodes, truth,
                                                  answers, limits, strict=True):
        r = judge(d, ep, hidden, response, dict(case, public_bits=len(d.public)))
        if r["terminal"] == "continue":
            r["terminal"] = "queue spent"
        check(not r["false_splits"] and (not r["sealed"] or not r["installed"]), "False positive")
        check(r["full"] <= limit["bounded"] <= limit["unrestricted"] == r["possible"],
              "Disagreement with information ceiling")
        check(r["queries"] == 28 and r["copies"] == 4 and r["installed"] <= 3 and
              r["tests"] <= 8 and all(k <= WIDTH for k in r["lengths"]), "Budget mismatch")
        check(r["scored_tape"]["before"] == r["scored_tape"]["after"], "Evaluation loan")
        rows.append(r)
    return rows, dict(queries=ident(queries), answers=ident(answers))
