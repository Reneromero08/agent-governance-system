"""Locate a change from a three-length to a two-length obstruction under uncertainty.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh ambiguity210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import sqrt

from band210 import check, committed, finish, options, pins, require
from cover210 import proof
from gas_boxes208 import enclose
from gas_gap208 import bounds, CUTS, PRIMES
from game210 import K, SITES
from prove210 import le
from support210 import projected
from witness210 import cases, inside, nearest, upper, PAD

SRC = ("ambiguity210.py", "support210.py", "witness210.py", "cover210.py", "game210.py",
       "gas_boxes208.py", "gas_gap208.py", "prove210.py", "verify188.py", "choose210.py",
       "cover.json", "support.json", "witnesses.json", "decisions.json", "gas_gap.json", "direct.json")
J, L = 3, 3
TICKS = 10**12
FULL = int(PAD*TICKS)


def common(table, group):
    return [j for j in SITES if all(table[j][k] for k in group)]


def blockers(table):
    minimal = []
    for n in range(1, len(K)+1):
        for group in combinations(K, n):
            if not common(table, group) and all(common(table, t) for t in combinations(group, n-1)):
                minimal.append([CUTS[k] for k in group])
    return minimal


def codes(table):
    return [c for c in range(1, 8) if all(common(table, [k for k in K if (c >> k) & 1 == b])
                                           for b in (0, 1))]


def locate(refs, cells, weights):
    # The minimizing weights are unknown. Any interior point can anchor
    # the uniform lower bound and can witness a feasible upper bound.
    exact = [inside(box, x) for box, x in zip(cells, weights, strict=True)]
    a, *ds = enclose(PRIMES, exact)
    d = ds[J]

    @lru_cache(maxsize=None)
    def test(t):
        target = tuple(bounds(pair, Q(t, TICKS)) for pair in zip(*(m[J] for m in refs), strict=True))
        reading = nearest(a, d, target)
        r = [v[0] for v in reading]
        low, cert = projected(cells, J, target, weights, r)
        high = upper(a, d, reading)
        require(low <= high, "Inconsistent projection")
        return dict(ticks=t, targets=r, lower=str(low), upper=str(high), certificate=cert)

    def bracket(field):
        # Bisection proposes endpoints. Only the final endpoint certificates
        # matter. The permitted rectangles themselves are nested.
        left, right = 0, FULL
        require(Q(test(left)[field]) >= 1 > Q(test(right)[field]), "No crossing")
        while right-left > 1:
            mid = (right+left)//2
            if Q(test(mid)[field]) >= 1:
                left = mid
            else:
                right = mid
        return left, right

    lo, hi = bracket("lower")[0], bracket("upper")[1]
    require(lo < hi and Q(test(lo)["lower"]) >= 1 > Q(test(hi)["upper"]), "Bad bracket")
    return dict(ticks_per_unit=TICKS, zero=test(0), before=test(lo), after=test(hi), full=test(FULL))


def classify(lower, attempts, edge, raw):
    table, evidence, tests = [], [], []
    for j in SITES:
        line = []
        for k in K:
            l = lower[j][k]
            if raw and (j, k) == (J, L):
                l = Q(edge["zero"]["lower"])
            u, tag = min((Q(z["direct" if raw else "padded"][j]), name)
                         for name, z in attempts[k].items())
            require(l <= u and (l >= 1 or u < 1), "Unclassified comparison")
            line.append(l >= 1)
            tests.append(le(Q(1), l) if l >= 1 else le(u, Q(1), True))
            evidence.append(dict(j=j, length=CUTS[k], lower=str(l), tag=tag, upper=str(u)))
        table.append(line)
    return dict(matrix=table, cells=evidence, minimal=blockers(table), codes=codes(table)), tests


def run(write):
    committed("cover", "support", "witnesses")
    src = pins(*SRC)
    covered = check("cover.json")
    w = next(r for r in check("witnesses.json")["rows"] if r["index"] == 26)
    choice, low, refs, cells, *_ = next(c for c in cases() if c[0]["index"] == 26)
    require(choice["valid"] and w["reference_ok"] and choice["packet"] == w["packet"] == 23,
            "Quarantined or wrong state")
    tag = min(w["attempts"][L], key=lambda t: Q(w["attempts"][L][t]["direct"][J]))
    edge = locate(refs, cells, w["attempts"][L][tag]["weights"])
    raw, a = classify(low, w["attempts"], edge, True)
    padded, b = classify(low, w["attempts"], edge, False)
    require([(j,k) for j in SITES for k in K if raw["matrix"][j][k] != padded["matrix"][j][k]]
            == [(J,L)], "Unexpected change")
    # Verify the point policy on each possible message, not just on the true length.
    calls = []
    groups = dict(raw=a, padded=b, transition=[le(Q(1), Q(edge["before"]["lower"])),
                                              le(Q(edge["after"]["upper"]), Q(1), True)])
    for r in covered["rows"]:
        focus = (r["band"], r["index"]) == (210,26)
        for code, row in enumerate(r["advice"]):
            for call in row["calls"]:
                if focus:
                    calls.append(dict(code=code, read=call["read"], group=call["group"]))
                    continue
                require(Q(call["bound"]) >= 1, "Another state blocks a code")
                groups.setdefault("advice"+str(code), []).append(le(Q(1), Q(call["bound"])))
    for verdict in (raw, padded):
        allowed = [c for c in range(8) if all(t["read"] in common(verdict["matrix"], t["group"])
                                               for t in calls if t["code"] == c)]
        require(allowed == verdict["codes"] and not common(verdict["matrix"], K), "Rule lost a feasible split")
    require([c["code"] for c in covered["codes"] if not c["blind"]] == padded["codes"], "Changed policy")
    cert = proof(groups)
    print("Minimal obstructions", raw["minimal"], padded["minimal"], "working codes", raw["codes"], padded["codes"])
    print("Padding bracket", edge["before"]["ticks"], edge["after"]["ticks"], "over", TICKS)
    print("Bounds in error units", sqrt(Q(edge["zero"]["lower"])), sqrt(Q(edge["full"]["upper"])))
    print("Integer comparisons", sum(cert["counts"].values()), cert["status"])
    finish("ambiguity.json", src, write, index=26, packet=23, sites=check("gas_gap.json")["sites"][1:],
           lengths=CUTS, anchor=tag, edge=edge, raw=raw, padded=padded, calls=calls, lean=cert,
           scope="Retrospective. Same weight boxes throughout. Only the target padding changes. "
           "Both meshes and all 63 other usable states checked. State 17 on 210 remains excluded.")


if __name__ == "__main__":
    run(options(__doc__).write)
