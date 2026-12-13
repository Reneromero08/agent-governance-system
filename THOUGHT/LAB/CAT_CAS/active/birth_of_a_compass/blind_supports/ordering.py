"""Post hoc accounting for the time at which calibration spends its error budget.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ordering.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
import json
from random import Random

from evidence import HERE, Loan, bench, check, collect, rank
from laboratory import Stream, world
from corroborate import audit


def diagnose(loan, row, shift):
    m, width, seed, f, bias, mode = row[:6]
    check(mode == "one", "Wrong condition")
    seed += shift
    table, cells = world(m, width, seed)
    at = Random(seed+93).randrange(2, m+2) if shift else 2
    need, rows = {}, []
    for j, p in enumerate(("all", "cycle", "focus")):
        draw = Stream(cells, seed, bias, (1, at, 0), loan)
        result = collect(m, 1, f, p, draw.read, loan)
        ledger = result.ledger
        audit(result, table, 1, draw.bad)
        check(result.plan is not None and sum(result.plan.stock) == row[8], "Price")
        if not shift:
            check(len(ledger.calls) == row[6+3*j], "Baseline drift")
        used, detection = {}, None
        for a, i, x in ledger.calls:
            if a == 0:
                continue
            h = used.setdefault(i, Counter())
            h[x] += 1
            if len(h) == 3 and detection is None:
                detection = sum(c.total() for c in used.values())
            if not j:
                _, b, c = rank(h)
                if b > c and (i != at or len(h) == 3):
                    need.setdefault(i, h.total())
        check(len(need) == m, "Incomplete reference")
        delta = [used.get(i, Counter()).total()-cost for i, cost in need.items()]
        over = sum(max(x, 0) for x in delta)
        omitted = sum(max(-x, 0) for x in delta)
        check(sum(need.values())+over-omitted == sum(a == 1 for a, _, _ in ledger.calls),
              "Decomposition")
        rows.append(dict(calls=len(ledger.calls), after_minimum=over,
                         short_of_minimum=omitted, detected=int(detection is not None),
                         detection_sum=detection or 0, encountered=draw.bad))
    return rows


def evaluate():
    pin = {p: sha256((HERE/p).read_bytes()).hexdigest() for p in ("ordering.py", "results.json")}
    loan, result = Loan(12201823), {}
    cases = json.loads((HERE/"results.json").read_text())["paired"]["costs"]
    for shift, label in ((0, "original"), (4000000, "fresh")):
        totals, digest = [Counter() for _ in range(3)], sha256()
        for row in cases:
            if row[5] == "one":
                entries = diagnose(loan, row, shift)
                for total, entry in zip(totals, entries):
                    total.update(entry)
                digest.update(json.dumps(entries, sort_keys=True).encode("ascii"))
        result[label] = dict(by_policy=dict(zip(("all", "cycle", "focus"), totals)),
                             digest=digest.hexdigest())
        print(label, totals, flush=True)
    return dict(sources=pin, results=result, receipt=loan.receipt())


if __name__ == "__main__":
    opts = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"ordering.json"), opts.write)
