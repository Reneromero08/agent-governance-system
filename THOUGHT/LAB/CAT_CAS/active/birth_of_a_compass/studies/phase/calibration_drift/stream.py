"""Evaluate live checks and cumulative delays under persistent calibration changes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B stream.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from collections import Counter, defaultdict, deque
from hashlib import sha256
from math import lcm, prod
from random import Random

import bench
from bench import require, pop
import renewal
import witness

TICKS = 384


def inputs(device):
    seed = device.seed
    ordinary, rich, changes = (Random(seed+i) for i in (10, 11, 12))
    order = changes.sample(range(device.model.size), 48)
    swaps = [(i, bench.random_swap(device, i, changes)) for i in order]
    dims = pop.levels(device.live.widths)
    period = lcm(*device.live.widths)
    for t in range(TICKS):
        shift = (ordinary.randrange(1, period+1) if t % 2 == 0 else
                 prod(p**rich.randrange(e+1) for p, e in dims))
        start = t//48*6
        yield shift, (swaps[start:start+6] if t % 48 == 0 else [])


def transient(device, shift, policy, history, tick, digest):
    """One changed, unqueried handle gives exactly the clean paid history."""
    unseen = set(range(device.model.size)) - {i for _, i, _ in history}
    i = min(unseen)
    other = bench.reverse_task(device, i, shift)
    altered = bench.changed(device, i, other)
    market = bench.Market(device, shift, {i: altered})
    replay, payments = bench.execute(market, policy, digest)
    actual = bench.rig.hit(device.row, shift, altered, (device.anchors[i],)) ^ device.live.flips[i]
    require(replay == tick and payments == history and actual != tick.prediction[i] and
            tuple(market.anchors) == device.anchors, "Transient did not preserve all paid state")
    return dict(handle=i, swap=other, actual=actual, logical=tick.prediction[i])


def run(device, decide, stream, method, moving, digest):
    n = device.model.size
    latest = [0]*n
    anchors = device.anchors
    faults, waiting = {}, {}
    rng = Random(device.seed+13)
    windows = deque(maxlen=renewal.WINDOW)
    counters = Counter()
    delays = Counter()
    worst_age = peak = 0
    example = None
    events = []
    for now, (shift, swaps) in enumerate(stream, 1):
        for i, other in swaps if moving else ():
            require(i not in faults, "Repeated fault")
            faults[i] = bench.changed(device, i, other)
            waiting[i] = now
            counters["changes"] += 1

        order = rng.sample(range(n), n) if method == "random" else ()

        def policy(ask):
            return renewal.tick(ask, decide, method, latest, now, order)

        market = bench.Market(device, shift, faults, anchors)
        result, history = bench.execute(market, policy, digest)
        if now == 1 and not moving and method == "deadline":
            example = transient(device, shift, policy, history, result, digest)
        anchors = tuple(market.anchors)
        require(market.costs["reference"] == len(set(result.checked)), "Duplicate charge")
        for i in result.checked:
            latest[i] = now
        for i in result.repairs:
            require(i in waiting and bench.rig.hit(device.row, 0, faults[i], (anchors[i],)),
                    "False or incomplete repair")
            start = waiting.pop(i)
            delay = now-start+1
            delays[delay] += 1
            events.append((i, start, delay))
        windows.append(sum(1 << i for i in result.checked))
        if len(windows) == windows.maxlen:
            mask = 0
            for row in windows:
                mask |= row
            counters["windows"] += 1
            counters["incomplete_windows"] += mask.bit_count() != n
            require((mask.bit_count() != n) == (now-min(latest) >= renewal.WINDOW),
                    "Age and window checks disagree")
        worst_age = max(worst_age, now-min(latest))
        peak = max(peak, len(result.extra))
        counters.update(market.costs)
        counters["extra"] += len(result.extra)
        counters["repaired_by_extra"] += len(result.late_repairs)
        counters["pending_ticks"] += len(waiting)
        counters["cases"] += 1
        counters["correct"] += result.prediction == device.live.measure(shift)
    counters["unrepaired"] = len(waiting)
    counters["on_time"] = sum(v for d, v in delays.items() if d <= renewal.WINDOW)
    counters["repaired"] = sum(delays.values())
    require(counters["changes"] == counters["repaired"]+len(waiting), "Fault ledger")
    return dict(scores=counters, delay_histogram=delays, peak_extra=peak, oldest=worst_age,
                events=events, still_pending=sorted(waiting.items()), transient=example)


def summarize(entries):
    counts, delays = Counter(), Counter()
    for entry in entries:
        counts.update(entry["scores"])
        delays.update(entry["delay_histogram"])
    return dict(scores=counts, delay_histogram=delays, peak_extra=max(e["peak_extra"] for e in entries),
                oldest=max(e["oldest"] for e in entries), longest_repaired=max(delays, default=0),
                delay_sum=sum(k*v for k, v in delays.items()))


def evaluate():
    tape, digest = pop.tape_state(), sha256()
    devices = []
    ledger = defaultdict(lambda: defaultdict(list))
    for index in range(12):
        device = bench.setup(index, 1381000+1000*index, tape)
        stream = list(inputs(device))
        decide = witness.controller(device.model)
        detail = defaultdict(dict)
        for name in ("stable", "moving"):
            for method in renewal.METHODS:
                report = run(device, decide, stream, method, name == "moving", digest)
                detail[name][method] = report
                ledger[name][method].append(report)
        devices.append(dict(seed=device.seed, size=device.model.size, setup=device.costs, runs=detail))
    totals = {name: {m: summarize(records) for m, records in methods.items()}
              for name, methods in ledger.items()}

    def passed(methods):
        deadline = methods["deadline"]
        scores = deadline["scores"]
        return (scores["cases"] == scores["correct"] and scores["on_time"] == scores["changes"]
                and scores["incomplete_windows"] == 0 and deadline["peak_extra"] <= renewal.BUDGET
                and scores["extra"] < methods["oldest"]["scores"]["extra"])

    paths = ("RENEWAL.md", "renewal.py", "stream.py", "certified.json")
    return dict(primary=all(map(passed, totals.values())), totals=totals, devices=devices,
                tape=pop.receipt(tape), decisions_sha256=digest.hexdigest(), sources=bench.sources(paths))


if __name__ == "__main__":
    args = bench.options()
    data = evaluate()
    bench.write_or_check(data, "streams.json", args.write)
    fields = ("correct", "changes", "on_time", "unrepaired", "extra", "repaired_by_extra",
              "incomplete_windows", "pending_ticks", "search", "pulses")
    print("primary", data["primary"])
    print("stream method", *fields, "longest_repaired oldest")
    for name, methods in data["totals"].items():
        for method, info in methods.items():
            print(name, method, *(info["scores"][k] for k in fields),
                  info["longest_repaired"], info["oldest"])
