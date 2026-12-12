"""Retrospective replay of archived radii and first-three identity tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B history_check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 calibrate smoothing in earlier bands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical comparisons are exploratory
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from math import erfc, log, pi

import numpy as np

from panel import HERE, load, previous, record, require
from smoothing import Dirichlet, critical_function, root_scan, sharper
from probe import first_errors, labels

PASS_FILES = {40: (8, "eight_prime"), 50: (10, "ten_prime"), 60: (10, "accurate_wave_results"),
              70: (12, "twelve_prime"), 80: (14, "fourteen_prime"), 90: (16, "sixteen_prime"),
              100: (16, "results"), 110: (16, "results"), 120: (19, "results_19")}
REPLAYS = {70: 10, 80: 12, 90: 14, 100: 16, 110: 15, 120: 16}


def archive(lo, name):
    return load(HERE.parent / f"spectral_{lo}_{lo+10}" / (name+".json"))


def scale(lo):
    """One documented passing budget per band. No minimality assumption."""
    n, filename = PASS_FILES[lo]
    result = archive(lo, filename)
    if 70 <= lo <= 100:
        result = result["scores"]["confirmation"]
    elif lo == 110:
        result = result["budgets"][str(n)]["confirmation"]
    elif lo == 120:
        result = result["views"]["1537"]
    require(result["summary"]["fourth_end_to_end"] == len(result["rows"]) and
            result["summary"]["wrong_threshold_pairs"] == 0, "Pass count changed")
    q = previous.PRIMES[n]
    ratio = 2*pi*q/(lo+5)
    return dict(budget=n, states=len(result["rows"]), first_missing=q, ratio=ratio,
                leading_weight_G2=.5*erfc(log(ratio)))


def instruments(lo, n):
    packet = archive(lo, "waves" if lo == 120 else "predictions")
    if lo == 120:
        prime = archive(lo, f"predictions_{n}")["prime"]
        wave = packet["views"]["1537"]
    elif lo == 110:
        prime = packet["budgets"][str(n)]["prime"]
        wave = packet["wave"]["confirmation"]
    else:
        prime = (archive(lo, "arithmetic_window_predictions") if lo == 70 else packet)["prime"]
        wave = packet["views"]["confirmation"]["wave"]
    inputs = archive(lo, "recovered_inputs" if lo == 100 else "reference_inputs")["forms"]
    refs = archive(lo, "references")["forms"]
    require(packet["labels"] == labels(refs) == labels(inputs) and all(r["valid"] for r in refs),
            "Reference labels differ")
    return prime, wave, inputs, [r["searches"][-1]["zeros"] for r in refs]


def replay(item):
    n, form, original = item
    primes = previous.PRIMES[:n]
    coeff = (form["weights"][:n] if "weights" in form else
             [form["coefficients"][q-1] for q in primes])
    series = Dirichlet(primes, np.array(coeff, float))
    radius = original["fit"]["r"]
    check = root_scan(critical_function(series, radius))
    archived = original["first_three"]+[original["fourth"]]
    drift = max(abs(x-y) for x, y in zip(archived, check, strict=True))
    require(drift < 1e-7, f"Original AFE failed to replay at {form['index']}")
    new = root_scan(sharper(series, radius))
    return dict(first_three=new[:3], fourth=new[3] if len(new) == 4 else None,
                receipt=original["receipt"], drift=drift)


def summarize(original, wave, inputs, refs, new):
    result = dict(max_replay_drift=max(r["drift"] for r in new))
    for name, view in (("G2", original), ("G4", new)):
        score = previous.measure(dict(labels=labels(inputs), wave=wave), view, [z[3] for z in refs])
        errors = first_errors(view, refs)
        s = score["summary"]
        result[name] = dict(identified=s["correct_identity"], end_to_end=s["fourth_end_to_end"],
                            wrong_pairs=s["wrong_threshold_pairs"], max_first=float(max(errors)),
                            max_fourth=s["fourth_all_labels"]["max"],
                            failed=[r["index"] for r in score["rows"] if not r["end_to_end"]])
    return result


def history(workers):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for lo in PASS_FILES:
            info = dict(passing=scale(lo))
            if lo in REPLAYS:
                n = REPLAYS[lo]
                old, wave, forms, refs = instruments(lo, n)
                new = list(pool.map(replay, ((n, x, y) for x, y in zip(forms, old, strict=True))))
                info.update(budget=n, **summarize(old, wave, forms, refs, new))
                print(lo, n, info["G2"]["end_to_end"], info["G4"]["end_to_end"], flush=True)
            out[str(lo)] = info
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    record(HERE / "history.json", history(args.workers), args.write)
