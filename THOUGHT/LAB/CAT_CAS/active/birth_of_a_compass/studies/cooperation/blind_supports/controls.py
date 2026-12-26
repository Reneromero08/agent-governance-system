"""Try nonpath signals and independent adverse controls against the learned plan.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B controls.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
from itertools import accumulate, combinations
import json
from math import comb

from evidence import EXTERIOR, HERE, Ledger, Loan, bench, check, collect, respond
from corroborate import audit
from laboratory import Stream, world
from resolve import solve
from direct import direct
from cover import Purchase

SEED = 12201598


def physical(table, plan, fail=False):
    """Exhaust serial choices, including 64-symbol masks and both settings."""
    offsets = list(accumulate(plan.stock, initial=0))
    cases = 0
    digest = sha256()
    for target in range(len(table)*2):
        i, x = divmod(target, 2)
        for k in range(plan.f+1):
            for bad in combinations(range(offsets[-1]), k):
                used, trace = [0]*len(table), []

                def answer(p, mask):
                    cell = 1 << x if p == i else table[p][i]
                    serial = offsets[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], "Overspend")
                    if cell & mask not in (0, cell):
                        trace.append((serial, mask, cell, None))
                        raise ValueError("Split a possible support")
                    bit = int(bool(mask & cell)) ^ (serial in bad)
                    trace.append((serial, mask, cell, bit))
                    return bit

                try:
                    check(respond(plan, answer) == target, "Wrong decision")
                except ValueError as err:
                    if not fail or str(err) != "Split a possible support":
                        raise
                    return dict(target=target, bad=bad, trace=trace, failure=str(err))
                digest.update(repr((target, bad, trace)).encode("ascii"))
                cases += 1
    check(not fail and cases == len(table)*2*sum(comb(offsets[-1], k)
                                               for k in range(plan.f+1)), "Incomplete control")
    return dict(cases=cases, digest=digest.hexdigest())


def controls(loan):
    rows = []
    for m in (4, 6, 8):
        for j, kind in enumerate(("path", "cycle", "cliques", "disjoint")):
            seed = SEED+100*m+j
            table, cells = world(m, m, seed, other=kind)
            f = 1 if m == 4 else 2
            draw = Stream(cells, seed, 4, (1, 2, 0), loan)
            record = collect(m, 1, f, "focus", draw.read, loan)
            unknown, depth = audit(record, table, 1, draw.bad)
            check(record.plan, ("No certificate", m, kind))
            plan = record.plan
            expected, _ = solve(table, f, loan)
            check(sum(expected.stock) == sum(plan.stock), "Optimizer disagreement")
            row = dict(m=m, kind=kind, calls=len(record.ledger.calls),
                       unresolved=unknown, depth=depth, cost=sum(plan.stock),
                       replay=physical(record.ledger.table(1), plan))
            if m == 4 and kind in ("path", "disjoint"):
                other = direct(table, f)
                check(other["minimum"] == sum(plan.stock), "Physical minimax")
                row["direct"] = other
            rows.append(row)
            print("control", m, kind, row["cost"], flush=True)
    return rows


def negatives(loan):
    table, cells = world(4, 4, SEED)
    draw = Stream(cells, SEED, 0, None, loan)
    result = collect(4, 0, 1, "focus", draw.read, loan)
    check(not result.plan and result.reason == "insufficient evidence", "False release")
    # Give an unsafe reader a distinct observed letter in every cell,
    # without ever showing the shared neighbor on its other side.
    raw = [row.copy() for row in table]
    for p in range(2):
        row = [4 << j for j in range(5)]
        raw[p][1-p] = EXTERIOR
        for i in range(4):
            raw[p][2+i] = row[i] | row[i+1]
    naive = [row.copy() for row in raw]
    for p in range(2):
        for j in range(4):
            naive[p][2+j] = 4 << j
    early, _ = solve(loan.carry(naive), 1, loan)
    bad = physical(raw, early, fail=True)

    # A fake second letter occupies the only apparently empty slot.
    # The conservative reader can keep both branches possible.
    hidden = None
    for i in range(2, 6):
        truth = [row.copy() for row in raw]
        truth[1][i] = (4 << (i-2)) | (4 << 6)
        rows = []
        for allowance in (0, 1):
            memory = Ledger(4, allowance)
            for p in range(2):
                for j in range(2, 6):
                    first, second = j-2, j-1
                    seq = [first, first, second, second]
                    if p == 1 and j == i:
                        seq = [first, first, second]
                    for symbol in seq:
                        memory.add(p, j, symbol)
            rows.append(memory.table(1))
        if not (truth[1][i] & ~rows[0][1][i] and
                truth[1][i] & rows[1][1][i] == truth[1][i]):
            continue
        hidden = dict(peer=i, true=truth[1][i], underspecified=rows[0][1][i],
                      conservative=rows[1][1][i])
        break
    check(hidden, "Bad allowance control")
    return dict(nevershown=dict(reason=result.reason, calls=len(result.ledger.calls)),
                naive=bad, wrong_budget=hidden)


def unclear(loan):
    ref = json.loads((HERE/"results.json").read_text())["paired"]["examples"]["focus"]
    m, _, _, f, _, mode = ref["config"]
    check(mode == "clean", "Witness changed")
    state = Ledger(m, 0)
    for call in ref["calls"]:
        state.add(*call)
    check(len(state.unresolved(1)) == 2, "Known table")
    # At each unresolved cell exactly one letter has been observed.
    # Retain that singleton, or add any one of the other 63 letters.
    check(all(state.envelope[1, i][0].bit_count() == 1 for i in state.unresolved(1)),
          "Unknown cardinality")
    plan = Purchase(**loan.carry(ref["plan"]))
    check(f == plan.f and m == 8, "Benchmark")
    return dict(worlds=64**2, calls=len(state.calls), cost=sum(plan.stock),
                replay=physical(state.table(1), plan))


def evaluate():
    loan = Loan(SEED)
    names = ("controls.py", "results.json", "../ambiguous_peers/direct.py")
    sources = {p: sha256((HERE/p).read_bytes()).hexdigest() for p in names}
    return dict(sources=sources, negatives=negatives(loan), witness=unclear(loan),
                controls=controls(loan), receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"controls.json"), options.write)
