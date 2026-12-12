"""Check shared reflection fits before computing and comparing root estimates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B calibrated.py truncated --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect common-mode errors in an adaptive observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective scoring of an exploratory same-band intervention
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import adaptive as a

LIMIT = 1e-6
ADAPT = a.HERE / "calibrated.json"
CONTROLS = a.HERE / "calibrated_fixed.json"
BUDGETS = (9, 10, 11)


def kernel(step, offset):
    x = (np.arange(-4, 5-offset)+offset/2)*step
    return np.exp(-(a.LINE[:, None]-.5)*x)


SMALL = kernel(.02, 0)
CHECKS = {step: kernel(step, 1) for step in (.08, .02)}


def calibrate(prefix, rng):
    inst = a.Instrument(prefix, rng)
    spectrum = inst.series.evaluate(a.LINE)
    spectrum[[0, -1]] *= .5
    fits = []
    for step in (.08, .02):
        if step == .02:
            inst.r, inst.defect = a.Fit(SMALL, a.LINE, spectrum).fit(152)
        test = a.Fit(CHECKS[step], a.LINE, spectrum).defect(inst.r)
        fits.append(dict(step=step, r=inst.r, training=inst.defect, held_out=test))
        if max(inst.defect, test) <= LIMIT:
            return inst, fits, True
    return inst, fits, False


def observe(next_weight, rng):
    trace, prefix = [], []
    for n in a.PATH:
        while len(prefix) < n:
            prefix.append(next_weight())
        inst, fits, valid = calibrate(prefix, rng)
        result = (a.choose(lambda width: inst.roots(width, 3)) if valid
                  else dict(triples={}, gaps_ticks={}, chosen=None))
        trace.append(dict(budget=n, fits=fits, valid=valid, **inst.info(), **result))
        width = result["chosen"]
        if width is not None:
            pred = inst.roots(width, 4)
            a.require(pred[:3] == result["triples"][str(width)], "Post-stop triple drift")
            return dict(trace=trace, budget=n, width=width, prediction=pred)
    return dict(trace=trace, budget=a.PATH[-1], width=None, prediction=[])


def blind_job(job):
    i, values = job
    return observe(iter(values).__next__, np.random.default_rng([538044, i]))


def fixed_job(job):
    i, values = job
    out = {}
    for n in BUDGETS:
        inst, fits, valid = calibrate(values[:n], np.random.default_rng([538045, i, n]))
        roots = {str(width): inst.roots(width, 4) for width in a.WIDTHS}
        out[str(n)] = dict(budget=n, fits=fits, valid=valid, **inst.info(), predictions=roots)
    return out


def provenance():
    return dict(sources=a.sources(), streams_sha256=a.digest(a.OBSERVATIONS),
                policy_sha256=a.digest(Path(a.__file__)), repair_sha256=a.digest(Path(__file__)),
                plan_sha256=a.digest(a.HERE / "FIT_CHECK.md"))


def run(stage, workers):
    start = provenance()
    raw = a.load(a.OBSERVATIONS)
    streams = raw["streams"]
    a.require(len(streams) == a.STATES and raw["sources"] == a.sources()
              and raw["primes"] == list(a.PRIMES), "Source mismatch")
    if stage == "truncated":
        streams = [x[:r["budget"]] for x, r in zip(streams, a.load(ADAPT)["rows"], strict=True)]
    if stage == "fixed":
        a.require(ADAPT.is_file(), "Freeze decisions first")
    work = fixed_job if stage == "fixed" else blind_job
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, row in enumerate(pool.map(work, enumerate(streams)), 1):
            rows.append(row)
            if k % 16 == 0:
                print(f"Calibrated {stage} {k}/{a.STATES}", flush=True)
    a.require(start == provenance(), "Sources changed")
    return dict(**start, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("blind", "truncated", "fixed"))
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    a.require(args.stage != "truncated" or not args.write, "Truncated replay is check-only")
    output = CONTROLS if args.stage == "fixed" else ADAPT
    a.record(output, run(args.stage, args.workers), args.write)
