"""Compute fourth predictions only after all purchases and pairings are sealed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from band170 import COUNT, HERE, STREAMS, load, pins, record, require
from observe170 import Locked, STEPS
from guess170 import GUESSES
from choose170 import SEALED, bank, seal

PREDICTIONS = HERE/"predictions.json"


def forecast(job):
    j, name, prefix, r, triple = job
    fit = Locked(prefix, r, [538090, j, len(prefix)])
    values = fit.roots(8, 4)
    if triple is not None:
        require(triple == values[:3], "Frozen first three changed")
    return j, name, values


def predict(workers):
    frozen = pins("forecast170.py", "decisions.json", "guesses.json", "streams.json")
    require(load(SEALED) == seal(), "Unsealed decisions")
    guesses = load(GUESSES)["estimates"]
    jobs = []
    streams = load(STREAMS)["streams"]
    for j, (raw, entries) in enumerate(zip(streams, bank(), strict=True)):
        for n in STEPS:
            entry = entries[str(n)]
            jobs.append((j, str(n), raw[:n], entry["fitted_r"], entry["eight"]))
        filled = entries["imputed"]
        jobs.append((j, "imputed", raw[:10]+[filled["value"]], filled["fitted_r"],
                     filled["eight"]))
        if guesses[j] is not None:
            jobs.append((j, "wave", raw[:10]+[guesses[j]["value"]], entries["10"]["fitted_r"],
                         None))
    rows = [{} for _ in range(COUNT)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for j, name, readings in pool.map(forecast, jobs):
            rows[j][name] = readings
    require(pins(*frozen) == frozen, "Source drift")
    return dict(sources=frozen, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = p.parse_args()
    record(PREDICTIONS, predict(args.workers), args.write)
