"""Check the schedule, the fault margins and actual executions independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn the order and cost of using complementary observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import accumulate, combinations
from math import comb
from struct import pack

from planner import check, respond


def verify(table, plan):
    """Check a sufficient certificate. No assumption that the graph is acyclic."""
    n = len(table)
    f = plan.f
    check(sorted(plan.order+plan.screen+plan.peers) == list(range(n)), "Partition")
    check(len(plan.stock) == len(plan.tests) == n, "Panel size")
    check(all(t == 3 if p == i else t > 0 and not t & 3
              for p, row in enumerate(table) for i, t in enumerate(row)), "Private collision")
    check(all(c >= 2*f+1 for c in plan.stock), "Local deficit")
    check(all(plan.stock[i] == 2*f+1 for i in plan.peers), "Peer spending")
    stats = Counter(plans=1)
    actual = dict.fromkeys(plan.peers, 0)
    offset = 0
    for p in plan.screen:
        check(plan.stock[p] >= 2*f+2, "Cannot screen")
        for r in range(f+1):
            # First yes after r no replies. One last question at p.
            check(r+1+2*(f-r)+1 <= plan.stock[p], "Screen finish")
            check(f == 0 or 2*(f-1)+2 <= min(plan.stock), "Other survivor")
            stats["yes_positions"] += 1
    live = set(plan.order+plan.peers)
    for p in plan.order+plan.screen:
        screened = p in plan.screen
        tests = plan.tests[p]
        c = len(tests)
        check(c+(f+1 if screened else 0) == plan.stock[p], "Width")
        if not screened:
            live.remove(p)
            check(c >= 2*f+1 and all(mask & 3 == 2 for mask in tests), "Owner word")
            # At distance h <= f from one private word, any other possible
            # label has at most h-1 inversions left, the owner f-h.
            for h in range(1, f+1):
                e, delta = h-1, f-h
                check(2*(e+delta)+2 <= min(plan.stock), "Private branch short")
                stats["private_cases"] += 1
        for i in sorted(live):
            cell = table[p][i]
            code = 0
            for j, test in enumerate(tests):
                check(cell & test in (0, cell), "Wiring-dependent question")
                code += bool(cell & test) << j
            if not screened:
                check(f < code.bit_count() < c-f, "Owner too close")
            if i in actual:
                actual[i] += code << offset
            stats["cells"] += 1
        offset += c
    check(plan.words == list(actual.values()), "Signature drift")
    check(len(set(plan.words)) == len(plan.peers), "Unresolved pair")
    # Distinct signatures allow at most one full-budget peer. For any
    # received word the others can afford two markers per remaining
    # error and two honest tests. The default needs only one honest test.
    check(2*f+1 <= min(plan.stock) and (not f or 2*(f-1)+2 <= min(plan.stock)), "Tail")
    return stats


def marker_check():
    """Enumerate the inequalities used by finish including a possible fixed label."""
    cases = 0
    for f in range(4):
        for delta in range(f+1):
            for e in range(f+1-delta):
                u = e+delta
                for hits in range(u+1):
                    # More than e additional hits makes this label impossible.
                    for extra in range(e+1):
                        total = hits+extra
                        required = u-hits+extra
                        if required <= e:
                            check(total >= delta and 2*hits >= total+delta, "Lost label")
                            check((required < e) == (2*hits > total+delta), "Marker tie")
                            cases += 1
    return cases


def replay(table, plan):
    n, f = len(table), plan.f
    starts = list(accumulate(plan.stock, initial=0))
    totals, paths, digest = Counter(), Counter(), sha256()
    roles = {q: "ordinary" for q in plan.peers}
    roles.update(dict.fromkeys(plan.order, "ordered"))
    roles.update(dict.fromkeys(plan.screen, "screened"))
    for target in range(2*n):
        i, x = divmod(target, 2)
        for k in range(f+1):
            for faults in combinations(range(starts[-1]), k):
                used = [0]*n
                trace = bytearray()

                def answer(p, test):
                    cell = (1 << x) if p == i else table[p][i]
                    check(cell & test in (0, cell), "Wiring-dependent question")
                    serial = starts[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], "Overspent")
                    bit = int(bool(cell & test)) ^ int(serial in faults)
                    trace.extend(pack("<IBI", p, bit, test))
                    return bit

                check(respond(plan, answer) == target, ("Decode", target, faults))
                digest.update(pack("<II"+"I"*k, target, k, *faults)+trace)
                totals[roles[i]] += 1
                paths[sum(used)] += 1
    count = sum(paths.values())
    check(count == 2*n*sum(comb(starts[-1], k) for k in range(f+1)), "Missed a trial")
    return dict(assignments=count, min=min(paths), max=max(paths), digest=digest.hexdigest(),
                by_target=dict(totals))
