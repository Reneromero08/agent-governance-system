"""Post-run exhaustive check by classifying faults on the queried copies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B coverage.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 find the smallest group that blocks a common decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two ordered overlap graphs with calibrated supports and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import accumulate, combinations
import json
from math import comb
from random import Random

from pathlib import Path
from runpy import run_path

# The inherited tape harness uses the top-level module name "experiment".
HERE = Path(__file__).resolve().parent
suite = run_path(str(HERE/"experiment.py"))
Loan, SEED, bench = suite["Loan"], suite["SEED"], suite["bench"]
alternate, joined, panel = suite["alternate"], suite["joined"], suite["panel"]
anonymous, buy = suite["anonymous"], suite["buy"]
check, respond = suite["check"], suite["respond"]


def exhaust(table, plan, brute):
    """Run one representative per possible ordered sequence of observed faults."""
    f = plan.f
    starts = list(accumulate(plan.stock, initial=0))
    total = starts[-1]
    counts, probes, digest = [0]*(f+1), Counter(), sha256()
    for label in range(2*len(table)):
        i, x = divmod(label, 2)

        def run(bad):
            trace, used, observed = [], [0]*len(table), []

            def answer(p, mask):
                cell = (1 << x) if p == i else table[p][i]
                check(mask & cell in (0, cell), "Wiring leak")
                serial = starts[p]+used[p]
                used[p] += 1
                check(used[p] <= plan.stock[p], "Stock")
                fault = serial in bad
                if fault:
                    observed.append(serial)
                bit = int(bool(mask & cell)) ^ fault
                trace.append((serial, mask, bit))
                return bit

            check(respond(plan, answer) == label, "Incorrect answer")
            return tuple(observed), tuple(trace)

        weights = Counter()
        prefix = [((), 0)]
        by_faults = [0]*(f+1)
        while prefix:
            bad, offset = prefix.pop()
            observed, trace = run(bad)
            check(observed == bad and (not bad or trace[offset-1][0] == bad[-1]), "Prefix")
            digest.update(repr((label, bad, trace)).encode("ascii"))
            k = len(bad)
            probes[k] += 1
            # Supersets of bad with extras only outside the trace give
            # identical decisions. Count them separately at every size.
            for size in range(k, f+1):
                multiplicity = comb(total-len(trace), size-k)
                by_faults[size] += multiplicity
                if brute:
                    weights[(size, trace)] += multiplicity
            if k < f:
                for j in range(offset, len(trace)):
                    prefix.append((bad+(trace[j][0],), j+1))
        for size, n in enumerate(by_faults):
            check(n == comb(total, size), "Serial count")
            counts[size] += n
        if brute:
            actual = Counter((k, run(bad)[1]) for k in range(f+1)
                             for bad in combinations(range(total), k))
            check(actual == weights, "Wrong trace multiplicity")
    return dict(by_faults=counts, by_observed=[probes[k] for k in range(f+1)],
                replays=sum(probes.values()), assignments=sum(counts), brute=brute,
                digest=digest.hexdigest())


def evaluate():
    names = ("coverage.py", "results.json")
    pin = {name: sha256((HERE/name).read_bytes()).hexdigest() for name in names}
    original = json.loads((HERE/"results.json").read_text())
    loan, out = Loan(SEED), []
    for row in original["benchmarks"]["rows"]:
        m, f, width = row["peers"], row["f"], row["block"]
        if f > 2:
            continue
        order = alternate(m) if width == m else joined(m, width)
        table, _ = anonymous(panel(order), Random(row["seed"]), loan)
        plan, cert = buy(table, f, loan)
        check(cert == row["certificate"] and sum(plan.stock) == row["copies"], "Plan drift")
        check(set(plan.screened+plan.low) == set(range(len(table))), "Coverage")
        result = exhaust(table, plan, m == 8)
        if row["replay"]["exhaustive"]:
            check(result["assignments"] == row["replay"]["assignments"], "Replay counts")
        out.append(dict(peers=m, f=f, block=width, stock=sum(plan.stock), **result))
        print(m, width, f, result["replays"], result["assignments"], flush=True)
    return dict(sources=pin, rows=out, receipt=loan.receipt())


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"coverage.json"), options.write)
