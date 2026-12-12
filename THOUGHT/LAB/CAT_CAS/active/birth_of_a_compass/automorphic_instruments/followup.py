"""Freeze independent fits and compare an additional critical root with published values.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json

import numpy as np
from scipy.optimize import brentq

from apparatus import U
from inputs import DATA, HERE, encode, hash_bytes, require
from reflection import construct
from roots import GRID
from run import RESULT, compare, observations

EXTENSION = HERE / "extension.json"
PRIMARY = "04bf11b44fbce7346d2b4bf965fe7ef07aea2564c77114b639e70900cfd69eff"
FOURTH_ZEROS = {1: 25.7999235601013, 2: 23.6900118314732,
                4: 23.0939623051538, 5: 22.3497093300588}


def roots(task, count=4):
    values = task(GRID)
    out = []
    for left, right, a, b in zip(GRID[:-1], GRID[1:], values[:-1], values[1:], strict=True):
        if a == 0. and b != 0.:
            out.append(round(float(left), 9))
        elif np.sign(a)*np.sign(b) < 0:
            x = brentq(lambda t: float(task([t])[0]), left, right, xtol=1e-11)
            out.append(round(float(x), 9))
        if len(out) == count:
            break
    return out


def wave_task(samples):
    weights = np.ones(len(U))*(U[1]-U[0])
    weights[[0,-1]] *= .5
    weighted = weights*samples
    return lambda t: np.sin(np.outer(t, U)) @ weighted


def fit(p, a):
    task, info = construct(p, a)
    return dict(**info, roots=roots(task))


def compare_next(wave, prime):
    gap = [[round(abs(a[3]-b[3]), 9) if len(a)==len(b)==4 else None
            for b in prime] for a in wave]
    correct = sum(gap[i][i] is not None and gap[i][i] <= .03 for i in range(len(gap)))
    false = sum(d is not None and d <= .03 and i != j
                for i, row in enumerate(gap) for j, d in enumerate(row))
    return dict(true=correct, false=false, distances=gap)


def run(write=False):
    require(hash_bytes(RESULT.read_bytes()) == PRIMARY, "Primary frozen results changed")
    main = json.loads(RESULT.read_bytes())
    require(all(hash_bytes((HERE/name).read_bytes()) == digest
                for name, digest in main["sources"].items()), "Primary source changed")
    data = json.loads(DATA.read_bytes())
    rows = data["forms"]
    waves, prime, wave_order, prime_order, audits = observations(rows, data["primes"])
    require(audits == main["acquisitions"]["receipts"], "Different borrowed observations")
    wave_fits = [roots(wave_task(samples)) for samples in waves]
    prime_fits = {n: [fit(p[:n], a[:n]) for p, a in prime] for n in (1, 3, 15)}
    # The fitter had no access to the cross-view maps or published ordinates.
    wave = [wave_fits[wave_order.index(j)] for j in range(len(rows))]
    fitted = {n: [local[prime_order.index(j)] for j in range(len(rows))]
              for n, local in prime_fits.items()}
    matches = {}
    for n, local in fitted.items():
        listed = [x["roots"] for x in local]
        matches[n] = dict(first_three=compare([a[:3] for a in wave], [b[:3] for b in listed]),
                          fourth=compare_next(wave, listed))
    pre = [f["roots"] for f in fitted[15]]
    reference = {}
    for j, row in enumerate(rows):
        known = FOURTH_ZEROS.get(row["index"])
        if known:
            def err(seq):
                return round(abs(seq[j][3] - known), 9) if len(seq[j]) == 4 else None
            reference[row["index"]] = dict(table=known, wave=err(wave), prime=err(pre))
    param = [round(abs(f["fitted_r"]-k["wave_parameter"]), 12)
             for f,k in zip(fitted[15], rows, strict=True)]
    files = ("FOLLOWUP.md", "reflection.py", "followup.py", "results.json")
    report = dict(wave=wave, prime_fits=fitted, matches=matches, references=reference,
                  parameter_error=param, sources={f: hash_bytes((HERE/f).read_bytes()) for f in files})
    raw = encode(report)
    if write:
        EXTENSION.write_bytes(raw)
    require(EXTENSION.read_bytes() == raw, "Follow-up differs on replay")
    for n, metrics in matches.items():
        print(n, {m: (score["true"],score["false"]) for m,score in metrics.items()}, flush=True)
    print("Fourth-root reference", reference)
    print("Parameter errors", param)
    print("Replay SHA-256", hash_bytes(raw))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    run(parser.parse_args().write)
