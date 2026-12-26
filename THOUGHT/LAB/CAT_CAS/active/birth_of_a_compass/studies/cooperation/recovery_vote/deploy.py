"""Compile a projected plan into a controller with early membership checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize fault recovery from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with calibrated supports and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "peer_projection"))
from project import Plan, allocations, ball, check, partition
from audit_plan import projected
from planner import finish
from margin import settle


@dataclass
class Controller(Plan):
    letters: list


def compile_plan(table, plan, loan):
    """Only fixed peer signals are needed beyond the projected tree."""
    axes, peers = partition(table)
    check(set(axes) == set(plan.axes) and set(peers) == set(plan.screened+plan.low),
          "Different roles")
    projected(table, plan)
    letters = [[] for _ in table]
    for p in axes:
        letters[p] = [table[p][i] for i in plan.low]
    return Controller(*loan.carry((plan.f, plan.stock, plan.axes, plan.screened, plan.low,
                                   plan.tree, letters)))


def respond(plan, answer, log=None, *, reverse=True):
    """Deploy using only the plan and actual one-bit replies.

    reverse=False is an intentionally broken experimental control.
    """
    f, low = plan.f, plan.low
    for j, p in enumerate(plan.screened):
        for r in range(f+1):
            if answer(p, 3):
                if log is not None:
                    log.append(("screen", p, r))
                if not f:
                    return 2*p+answer(p, 2)
                others = plan.screened[j+1:]+plan.axes+low
                return finish(answer, [(p, f-r)]+[(i, f-1) for i in others], p)

    # d counts physical mismatches, s counts copies already borrowed
    # from each low peer's stock. Keep all peers for final accounting.
    d, s = [0]*len(low), [0]*len(low)
    group = list(range(len(low)))
    left = f
    node = plan.tree
    while isinstance(node[0], int):
        p, mask = node[:2]
        raw = vote = answer(p, mask)
        predicted = [int(bool(x & mask)) for x in plan.letters[p]]
        for j, bit in enumerate(predicted):
            d[j] += int(raw != bit)
        reversals = 0
        while left >= 2:
            j = next((j for j in group if predicted[j] != vote and
                      2*d[j] <= s[j]+left), None)
            if j is None:
                break
            check(d[j] > s[j] and s[j]+2 <= left, "Unfunded membership check")
            yes = answer(low[j], 3)
            s[j] += 1
            if log is not None:
                log.append(("ask", low[j], yes))
            if not yes:
                d[j] += 1
            else:
                left -= 1
                for k in range(len(low)):
                    d[k] += int(k != j)
                if reverse:
                    vote ^= 1
                    reversals += 1
        if log is not None:
            log.append(("edge", p, raw, vote, reversals))
        group = [j for j in group if predicted[j] == vote]
        node = node[2+vote]

    live = [(low[j], d[j]) for j in range(len(low)) if d[j] <= f]
    if log is not None:
        log.append(("leaf", *node, left, tuple(d), tuple(s)))
    if node[0] == "label":
        check(all(2*d[j] > s[j]+left for j in range(len(low)) if d[j] <= f),
              "Unfunded private margin")
        return settle(answer, f, node[1], left, live)

    check(live, "Empty physical leaf")
    last = node[1] if group and d[group[0]] <= f else live[0][0]
    check(all(2*d[j] >= s[j]+int(low[j] != last)
              for j in range(len(low)) if d[j] <= f), "Missing final copy")
    return finish(answer, [(i, f-cost) for i, cost in live], last)
