"""Check both branches independently and replay a deliberate early commitment.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from itertools import accumulate

from resolve import check, respond, roles
from deploy import respond as commit_early


def inspect(table, plan):
    axes, peers = roles(table)
    low = set(plan.low)
    check(axes == plan.axes and sorted(plan.low+plan.screened) == peers, "Roles")
    check(len(plan.stock) == len(table) and all(w >= 2*plan.f+1 for w in plan.stock),
          "Private floor")
    for i in peers:
        check(plan.stock[i] == 2*plan.f+1+(i not in low), "Peer stock")
    for p in axes:
        check(plan.letters[p] == [table[p][i] for i in plan.low], "Missing support")

    def audit(t, stock, alive, pool):
        if not isinstance(t[0], int):
            expected = ([["peer", i] for i in pool] + [["label", j] for j in alive])
            check((expected or [["empty"]]) == [t], "Unresolved leaf")
            return 1
        p, mask, left, right = t
        check(p in axes and stock[p], "Projected overspend")
        stock = stock.copy()
        stock[p] -= 1

        def bit(cell):
            check(cell & mask in (0, cell), "Split support on honest path")
            return int(bool(cell & mask))

        bits = {j: bit(1 << (j % 2) if j//2 == p else table[p][j//2]) for j in alive}
        nodes = 1
        for b, child in enumerate((left, right)):
            new = {j: r-(bits[j] != b) for j, r in alive.items() if r or bits[j] == b}
            kept = {i for i in pool if bit(table[p][i]) == b}
            nodes += audit(child, stock, new, kept)
        return nodes

    return audit(plan.tree, plan.stock, {2*p+x: plan.f for p in axes for x in (0, 1)}, low)


def control(table, plan):
    """Use the previous final-settlement routine outside its fixed-letter domain."""
    check(plan.f == 1, "Early control")
    starts = list(accumulate(plan.stock, initial=0))
    example, leaks, cases = None, 0, 0

    def run(controller):
        trace, log, used = [], [], [0]*len(table)

        def answer(p, test):
            i, x = divmod(target, 2)
            cell = (1 << x) if p == i else table[p][i]
            serial = starts[p]+used[p]
            used[p] += 1
            check(used[p] <= plan.stock[p], "Overspend")
            if cell & test not in (0, cell):
                trace.append([p, test, serial, None, cell])
                raise ValueError("Split")
            bit = int(bool(cell & test)) ^ (serial == bad)
            trace.append([p, test, serial, bit])
            return bit

        try:
            check(controller(plan, answer, log) == target, "Control decode")
        except ValueError as err:
            if str(err) != "Split" or controller is respond:
                raise
            return dict(split=True, trace=trace, log=log)
        return dict(split=False, trace=trace, log=log)

    for target in range(2*len(table)):
        for bad in range(-1, starts[-1]):
            cases += 1
            outcome = run(commit_early)
            if outcome["split"]:
                leaks += 1
                check(bad >= 0, "Honest leak")
                if example is None:
                    example = dict(target=target, faulty_serial=bad, early=outcome,
                                   guarded=run(respond))
    return cases, leaks, example
