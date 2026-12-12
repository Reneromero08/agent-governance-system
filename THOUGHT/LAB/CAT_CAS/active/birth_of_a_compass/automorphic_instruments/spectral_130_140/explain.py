"""Post-score decomposition of coefficient omissions and exchanged states.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B explain.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish local identification from reflection consistency
BRANCH_STATUS: OPEN
OFF_MOONSHOT: explanatory use of coefficients withheld during prediction
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from panel import BUDGETS, FULL, HERE, PRIMES, STATES, digest, load, previous, record, require
from exchange import N
from probe import RESULTS, labels, references
from smoothing import Dirichlet, KERNEL, LINE, PREDICTIONS, gamma_log
from prime_observer import nodes


def residuals(item):
    row, budget, full, radius = item
    # All n <= 256 containing at least one prime outside the known prefix.
    indices = np.arange(1, 257)
    remaining = indices.copy()
    for q in PRIMES[:budget]:
        while (remaining % q == 0).any():
            remaining[remaining % q == 0] //= q
    omitted = indices[remaining > 1]
    require(omitted[0] == previous.PRIMES[budget], "Unexpected first missing index")
    values = full[omitted-1]
    s = .5 + 1j*np.array(row["G2"][:3])
    z, w = nodes(2., 8)
    arguments = s[:, None] + z
    gamma = np.exp(gamma_log(arguments, row["r_fit"])-gamma_log(s, row["r_fit"]).real[:, None])
    terms = values*np.exp(-arguments[:, :, None]*np.log(omitted))

    def tail(weights):
        return 2*np.sum((weights*gamma)[:, :, None]*terms, axis=1).imag

    old = tail(w)
    new = tail(w*np.exp((z/4)**2-(z/2)**2))
    slopes = np.array(row["slope"][:3])
    result = dict(first=old[:, 0]/slopes, all_missing=old.sum(axis=1)/slopes,
                  effect_2=old.sum(axis=1), effect_4=new.sum(axis=1))
    if budget == N:
        series = Dirichlet(PRIMES[:N], full[np.array(PRIMES[:N])-1])
        spectrum = series.evaluate(LINE)
        spectrum[[0, -1]] *= .5
        fit = previous.ReflectionModel(KERNEL, LINE, spectrum)
        require(abs(fit.defect(row["r_fit"])-row["defect"]) <= 1e-14, "Reflection drift")
        result.update(swapped_defect=fit.defect(radius), original_defect=row["defect"])
    return result


def compare(prediction, actual):
    return dict(correlation=float(np.corrcoef(prediction, actual)[0, 1]),
                median_absolute_error=float(np.median(abs(prediction-actual))),
                same_sign=int(np.sum(np.sign(prediction) == np.sign(actual))))


def analyze(workers):
    swap = load(HERE / "exchange.json")
    require(swap["results_sha256"] == digest(RESULTS), "Results changed")
    ids = swap["labels"]
    aligned = [ids.index(i) for i in swap["controls"]["adjacent"]["donor_by_recipient"]]
    recipients = np.argsort(aligned)
    roots, _ = references(ids)
    actual = np.array(roots, float)[:, :3]
    full = np.array([f["coefficients"] for f in load(FULL)["forms"]], float)
    packets = load(PREDICTIONS)["budgets"]
    require(full.shape == (STATES, 256), "Unexpected coefficient panel")
    diagnostics = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n in BUDGETS:
            rows = packets[str(n)]
            require(labels(rows) == ids, "Input order differs")
            jobs = [(r, n, full[i], rows[recipients[i]]["r_fit"]) for i, r in enumerate(rows)]
            pieces = list(pool.map(residuals, jobs))
            errors = (np.array([r["G2"][:3] for r in rows])-actual).ravel()

            def column(name):
                return np.array([p[name] for p in pieces]).ravel()

            diagnostics[str(n)] = dict(
                first_missing=previous.PRIMES[n], roots=len(errors),
                first_term=compare(column("first"), errors),
                omitted_through_256=compare(column("all_missing"), errors),
                median_abs_G2=float(np.median(abs(column("effect_2")))),
                median_abs_G4=float(np.median(abs(column("effect_4")))))
            if n == N:
                old, new = column("original_defect"), column("swapped_defect")
                reflection = dict(original_median=float(np.median(old)), swapped_median=float(np.median(new)),
                                  original_max=float(old.max()), above_original_max=int(sum(new > old.max())),
                                  larger_than_donor=int(sum(new > old)), min_ratio=float(min(new/old)))
    return dict(reflection=reflection, withheld_terms=diagnostics,
                exchange_sha256=digest(HERE / "exchange.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record(HERE / "explanation.json", analyze(args.workers), args.write)
