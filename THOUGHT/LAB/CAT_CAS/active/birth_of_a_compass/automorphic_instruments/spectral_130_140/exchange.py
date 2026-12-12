"""Exploratory controls after scoring. Hold each arithmetic radius fixed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B exchange.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test what distinguishes nearby states at a fixed prime prefix
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deliberately mismatched packets need not be automorphic states
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import numpy as np

from panel import (ARITHMETIC, HERE, PRIMES, STATES, WAVES, digest, load, previous,
                   record, require)
from probe import MATCHES, RESULTS, as_prime, labels, references
from smoothing import Dirichlet, PREDICTIONS, root_scan, sharper

N = 16


def exchange(item):
    radius, coefficients, seed = item
    data = np.column_stack((PRIMES[:N], coefficients))
    packet, receipt = previous.borrow(data, np.random.default_rng(seed))
    series = Dirichlet(packet[:, 0].astype(int), packet[:, 1])
    t = root_scan(sharper(series, radius))
    return dict(first_three=t[:3], fourth=t[3] if len(t) == 4 else None, receipt=receipt)


def summarize(ids, wave, estimates, targets):
    run = previous.measure(dict(labels=ids, wave=wave), estimates, targets)
    s = run["summary"]
    require(s["tape_restored"] == STATES, "Loan restoration failed")
    return dict(identity=s["correct_identity"], wrong_pairs=s["wrong_threshold_pairs"],
                e2e=s["fourth_end_to_end"], fourth=s["fourth_all_labels"]["within"],
                failed=[r["index"] for r in run["rows"] if not r["end_to_end"]])


def experiments(workers):
    p = load(PREDICTIONS)
    w = load(WAVES)
    require(digest(MATCHES) == load(RESULTS)["matches_sha256"] and
            digest(PREDICTIONS) == load(MATCHES)["predictions_sha256"] and
            digest(ARITHMETIC) == p["inputs_sha256"] and
            digest(WAVES) == load(MATCHES)["wave_sha256"], "Custody error")
    rows = p["budgets"][str(N)]
    ids = labels(rows)
    require(ids == labels(w["forms"]) == labels(load(ARITHMETIC)["forms"]), "Label drift")
    coeff = np.array([r["weights"][:N] for r in load(ARITHMETIC)["forms"]], float)
    radii = np.array([r["r_fit"] for r in rows])
    order = np.argsort(radii)
    adjacent = np.empty(STATES, dtype=int)
    for j in range(0, STATES-3, 2):
        adjacent[order[j:j+2]] = order[j:j+2][::-1]
    adjacent[order[-3:]] = np.roll(order[-3:], -1)
    distant = np.empty_like(adjacent)
    distant[order] = np.roll(order, STATES//2)
    donors = dict(adjacent=adjacent, distant=distant)
    conditions = dict(shared=np.ones_like(coeff), rotated=np.roll(coeff, 1, axis=1),
                      adjacent=coeff[adjacent], distant=coeff[distant])
    estimates = dict(original=as_prime(rows, "G4"))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k, (name, values) in enumerate(conditions.items()):
            tasks = [(radii[i], values[i], [538032, k, i]) for i in range(STATES)]
            estimates[name] = list(pool.map(exchange, tasks))

    roots, _ = references(ids)
    targets = [r[3] for r in roots]
    out = {}
    for name, readings in estimates.items():
        entry = dict(recipient=summarize(ids, w["forms"], readings, targets))
        if name in donors:
            link = donors[name]
            require(sorted(link) == list(range(STATES)) and np.all(link != np.arange(STATES)),
                    "Donor schedule is not a derangement")
            aligned = [readings[i] for i in np.argsort(link)]
            entry.update(donor=summarize(ids, w["forms"], aligned, targets),
                         donor_by_recipient=[ids[i] for i in link],
                         median_radius_gap=float(median(abs(radii-radii[link]))))
        out[name] = entry
        print(name, entry["recipient"]["e2e"], entry.get("donor", {}).get("e2e"))
    return dict(budget=N, states=STATES, labels=ids, results_sha256=digest(RESULTS), controls=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record(HERE / "exchange.json", experiments(args.workers), args.write)
