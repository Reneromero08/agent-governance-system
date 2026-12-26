"""Test renewal capacity on new onsets and construct indistinguishable histories.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B speed.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from collections import Counter, defaultdict
from hashlib import sha256
from math import lcm, prod
from random import Random

import bench
from bench import pop, require
import deadline
import guard
import witness

BUDGETS = (1, 2, 3, 4, 6, 8)


def inputs(device):
    seed = device.seed
    ordinary, rich, changes = (Random(seed+i) for i in (10, 11, 12))
    handles = changes.sample(range(device.model.size), 48)
    times = changes.sample(range(1, 361), 48)
    swaps = {tick: (i, bench.random_swap(device, i, changes)) for tick, i in zip(times, handles)}
    dims = pop.levels(device.live.widths)
    period = lcm(*device.live.widths)
    for tick in range(1, 385):
        shift = (ordinary.randrange(1, period+1) if tick % 2 else
                 prod(p**rich.randrange(e+1) for p, e in dims))
        yield shift, swaps.get(tick)


def run(device, decide, blocks, rows, method, window, budget, digest, record=False):
    last = [0]*device.model.size
    anchors = device.anchors
    waiting, faults = {}, {}
    times, history = [], []
    counts = Counter()
    peak = 0
    for now, (shift, event) in enumerate(rows, 1):
        if event is not None:
            i, other = event
            require(i not in faults, "Repeat change")
            faults[i] = bench.changed(device, i, other)
            waiting[i] = now
            counts["changed"] += 1
        policy = deadline.policy(decide, method, blocks, last, now, window, budget)
        market = bench.Market(device, shift, faults, anchors)
        result, log = bench.execute(market, policy, digest)
        if record:
            history.append((result, log))
        anchors = tuple(market.anchors)
        require(len(result.extra) <= budget, "Budget exceeded")
        checked = set(result.required+result.extra)
        require(len(checked) == market.costs["reference"], "Redundant reference")
        peak = max(peak, len(result.extra))
        for j in checked:
            last[j] = now
        for j in result.repairs:
            require(j in waiting and bench.rig.hit(device.row, 0, faults[j], (anchors[j],)), "Bad repair")
            duration = now-waiting.pop(j)+1
            times.append(duration)
            counts["on_time"] += duration <= window
            counts["delay_sum"] += duration
        counts.update(market.costs)
        counts["extra"] += len(result.extra)
        counts["correct"] += result.prediction == device.live.measure(shift)
        counts["cases"] += 1
        if now >= window:
            counts["windows"] += 1
            counts["misses"] += now-min(last) >= window
    counts["unrepaired"] += len(waiting)
    return dict(scores=counts, max_delay=max(times, default=0), peak=peak,
                delays=Counter(times), deadline=window), history


def tight(device, decide, blocks, budget, digest):
    n, c = device.model.size, len(blocks)
    window = deadline.horizon(n, c, budget)
    base, records = run(device, decide, blocks, [(1, None)]*(3*window), "boundary",
                        window, budget, digest, True)
    necessary = set(records[0][0].required)
    require(len(necessary) == c and all(set(r.required) == necessary for r, _ in records),
            "Repeated input did not require precisely one reference per component")
    visited = {i for result, _ in records[:window-1] for i in result.required+result.extra}
    missing = sorted(set(range(n))-visited)
    require(missing and budget*(window-1) < n-c <= budget*window, "No strict lower bound")
    report = dict(budget=budget, horizon=window, witnesses=missing, checks=base["scores"]["extra"],
                  complete=base["scores"]["misses"] == 0, windows=base["scores"]["windows"],
                  exact=base["scores"]["correct"] == 3*window, invisible=False)
    for i in missing:
        label = device.anchors[i]
        law = device.laws[i]
        swap = next((j for j in range(len(law)) if j != label and
                     not bench.rig.hit(device.row, 1, law, (j,))), None)
        if swap is None:
            continue
        altered = bench.changed(device, i, swap)
        require(not bench.rig.hit(device.row, 0, altered, (label,)), "Anchor still live")
        changed = [(1, (i, swap))]+[(1, None)]*(window-1)
        other, replay = run(device, decide, blocks, changed, "boundary", window, budget, digest, True)
        report.update(handle=i, swap=swap, delay=other["max_delay"],
                      invisible=(records[:window-1] == replay[:window-1] and
                                 other["max_delay"] == window and other["scores"]["on_time"] == 1))
        break
    return report


def evaluate():
    tape, digest = pop.tape_state(), sha256()
    totals, delays, devices = defaultdict(Counter), defaultdict(Counter), []
    for index in range(12):
        device = bench.setup(index, 1481000+1000*index, tape)
        decide = witness.controller(device.model)
        blocks = tuple(guard.partitions(device.model))
        n, c = device.model.size, len(blocks)
        stream = list(inputs(device))
        entry = dict(seed=device.seed, size=n, mandatory=c, setup=device.costs, methods={})
        for label, method, window in (("joint24", "joint", 24), ("boundary24", "boundary", 24),
                                       ("tight", "boundary", deadline.horizon(n, c, 4))):
            report, _ = run(device, decide, blocks, stream, method, window, 4, digest)
            entry["methods"][label] = report
            totals[label].update(report["scores"])
            delays[label].update(report["delays"])
        entry["repeated"] = [tight(device, decide, blocks, b, digest) for b in BUDGETS]
        devices.append(entry)
    peak = max(row["methods"]["tight"]["peak"] for row in devices)
    t = totals["tight"]
    primary = (t["correct"] == t["cases"] and t["on_time"] == t["changed"] and
               not t["misses"] and not t["unrepaired"] and peak <= 4 and
               all(r["complete"] and r["exact"] and r["invisible"]
                   for d in devices for r in d["repeated"]))
    paths = ("SPEED.md", "deadline.py", "speed.py", "streams.json")
    return dict(primary=primary, scores=totals, peak=peak, delays=delays, devices=devices,
                tape=pop.receipt(tape), decisions_sha256=digest.hexdigest(), sources=bench.sources(paths))


if __name__ == "__main__":
    args = bench.options()
    result = evaluate()
    bench.write_or_check(result, "speed.json", args.write)
    print("primary", result["primary"], "peak", result["peak"])
    for method, totals in result["scores"].items():
        print(method, totals, "max", max(result["delays"][method]))
    print([(d["size"], d["mandatory"], d["methods"]["tight"]["deadline"],
            sum(int(r["invisible"]) for r in d["repeated"])) for d in result["devices"]])
