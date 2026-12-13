"""Independently enumerate every program and audit each learned support and stopping claim.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from collections import deque
from functools import reduce
from operator import or_

from common import WIDTH, check, ident
from views import BUDGET


def trace(n, stable, record):
    # Independent reference. Condition the exhaustive family directly using
    # the semantics proved in Aperture.lean. Never call the inference code.
    todo = deque([((1 << n)-1, 0)])
    seen, ranks, asked, history = set(), set(), set(), []
    finished = True
    while todo:
        view, depth = todo.popleft()
        queries = {view} | {view ^ (1 << j) for j in range(n) if view >> j & 1}
        ranks.update(queries)
        if len(ranks) > BUDGET:
            finished = False
            break
        asked.add(view)
        inside = [m for m in stable if m & view == m]
        support = reduce(or_, inside, 0)
        count = len(inside)+1
        dim = count.bit_length()-1
        check(1 << dim == count, "Not a binary family")
        history.append([view, support, dim, depth])
        if len(inside) <= 1 or support in seen:
            continue
        seen.add(support)
        for j in reversed(range(n)):
            if support >> j & 1:
                todo.append((support ^ (1 << j), depth+1))
    check(record["complete"] == finished and record["trace"] == ident(history) and
          record["queries"] == len(asked) and record["ranks"] == min(len(ranks), BUDGET),
          "Support trace, budget or stopping rule disagrees with exhaustive replay")
    return len(history)


def enumerate_panel(d, record):
    n = len(d.wires)
    full = (1 << n)-1
    signal = noise = previous = 0
    stable = {}
    for step in range(1, full+1):
        mask = step ^ (step >> 1)
        a, b = d.wires[(previous ^ mask).bit_length()-1]
        signal ^= a
        noise ^= b
        if noise == 0:
            stable[mask] = signal
        previous = mask
    minimal = [m for m in stable if not any(x != m and (x & m) == x for x in stable)]
    minimal.sort(key=lambda m: (m.bit_count(), m))
    legal = [m for m in minimal if m.bit_count() <= WIDTH]
    r = record["learned"]
    visits = trace(n, stable, r)
    if r["complete"]:
        check(r["family"] == minimal and r["status"] == ("witness" if legal else "absent"),
              "Incorrect completeness claim")
        check([sum(1 << j for j in word) for word in r["words"]] == legal, "Wrong legal programs")
    else:
        check(not r["family"] and not r["words"] and r["status"] == "unknown",
              "Released unfinished search")
    check(record["random"]["ranks"] == r["ranks"], "Rank bills differ")
    check(len(stable)+1 == 1 << record["x"]["capacity"], "Wrong initial dimension")
    tied = [x for x in range(1, 16) if not any((p & x).bit_count() % 2 for p in d.public)]

    def ceiling(bound):
        signals = [v for m, v in stable.items() if m.bit_count() <= bound]
        return 4*sum(any((a & x).bit_count() % 2 for a in signals) for x in tied)

    return dict(subsets=full, nonempty=len(stable), minimal=minimal, visits=visits,
                bounded=ceiling(WIDTH), unrestricted=ceiling(n), shortest=min(map(int.bit_count, stable)))
