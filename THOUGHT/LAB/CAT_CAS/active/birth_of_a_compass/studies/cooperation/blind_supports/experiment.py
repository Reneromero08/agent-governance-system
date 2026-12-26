"""Price incomplete, corrupt calibration on fixed streams and replay every release.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 discover a minimum common decision from incomplete faulty calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

from evidence import HERE, LIMIT, Loan, Ledger, bench, check, collect, respond, sample
from corroborate import audit, exhaustive
from laboratory import Stream, world
from resolve import solve

SEED = 12201543
POLICIES = ("all", "cycle", "focus")
NOISE = {"clean": (0, None), "one": (1, (1, 2, 0)), "reserve": (1, None)}


def run(loan, config, table, cells, policy, other=False):
    m, width, seed, f, bias, mode = config
    e, poison = NOISE[mode]
    stream = Stream(cells, seed, bias, poison, loan)
    result = collect(m, e, f, policy, stream.read, loan)
    if not other:
        check(stream.bad == int(poison is not None), "Scheduled substitution missed")
    unclear, depth = audit(result, table, e, stream.bad)
    calls = result.ledger.calls
    record = dict(calls=len(calls), first=sum(p == 0 for p, _, _ in calls),
                  unresolved=unclear, reason=result.reason, bad=stream.bad,
                  transcript=sha256(bytes(x for call in calls for x in call)).hexdigest())
    if result.plan:
        replay = sample(table, result.plan, seed)
        record.update(depth=depth, copies=sum(result.plan.stock), replay=replay)
    return record, result


def sources():
    names = ("PROTOCOL.md", "evidence.py", "laboratory.py", "corroborate.py",
             "experiment.py", "../two_paths/proof.json")
    return {n: sha256((HERE/n).read_bytes()).hexdigest() for n in names}


def panel_count(m, width, f):
    """Scoring only, based on the previous construction."""
    return (m+2)*(2*f+1)+2+m//width


def main_trials(loan):
    totals, summaries, examples = Counter(), {}, {}
    digest, costs = sha256(), []
    for m in (8, 12, 16):
        for width in (m, 4):
            for j in range(16):
                seed = SEED+10000*m+100*width+j
                table, cells = world(m, width, seed)
                f = (m//2-1).bit_length()
                for bias in (4, 1):
                    for mode in NOISE:
                        config = m, width, seed, f, bias, mode
                        key = str(bias)+"/"+mode
                        summary = summaries.setdefault(key, {p: Counter() for p in POLICIES})
                        row, records = [], {}
                        for p in POLICIES:
                            info, result = run(loan, config, table, cells, p)
                            records[p] = info
                            spent, remaining = info["calls"], info["unresolved"]
                            totals["runs"] += 1
                            totals["calls"] += spent
                            summary[p].update(calls=spent, first=info["first"], runs=1)
                            if result.plan:
                                check(info["copies"] == panel_count(m, width, f), "Price")
                                totals["sampled"] += info["replay"]["assignments"]
                                totals["released"] += 1
                                summary[p].update(released=1, partial=int(remaining > 0),
                                                  cells_left=remaining)
                                if remaining and (p not in examples or
                                                  remaining > examples[p]["info"]["unresolved"]):
                                    examples[p] = dict(config=config, info=info,
                                                       proof=result.proof,
                                                       plan=asdict(result.plan),
                                                       calls=result.ledger.calls)
                            else:
                                summary[p]["abstain"] += 1
                            row.extend([spent, remaining, info.get("copies")])
                        costs.append([*config, *row])
                        data = json.dumps(records, sort_keys=True, separators=(",", ":"))
                        digest.update(data.encode("ascii"))
                        for p in ("cycle", "focus"):
                            baseline = records["all"]["calls"]
                            diff = baseline-records[p]["calls"]
                            summary[p]["saved"] += diff
                            summary[p]["wins"] += int(diff > 0)
                            summary[p]["losses"] += int(diff < 0)
                        delta = records["cycle"]["calls"]-records["focus"]["calls"]
                        totals["focus_win_cycle"] += int(delta > 0)
                        totals["cycle_win_focus"] += int(delta < 0)
                        totals["tied"] += int(delta == 0)
            print("paired", m, width, dict(totals), flush=True)
    pooled = {}
    for p in POLICIES:
        sums = Counter()
        for records in summaries.values():
            sums.update(records[p])
        pooled[p] = dict(sums)
    return dict(totals=dict(totals), pooled=pooled, groups=summaries, examples=examples,
                digest=digest.hexdigest(), order=list(POLICIES), costs=costs)


def evaluate():
    loan, pin = Loan(SEED), sources()
    result = dict(sources=pin, small=exhaustive(), paired=main_trials(loan))
    result["receipt"] = loan.receipt()
    check(pin == sources(), "Inputs changed")
    print(result["paired"]["pooled"], flush=True)
    return result


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"results.json"), options.write)
