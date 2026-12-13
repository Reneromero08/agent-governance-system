"""Unblind after forecasts, join on eleven inputs and compute a same-radius control.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reveal.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D

from base37 import BANDS, KNOWN, NEW, P, check, finish, load, old, options, pins, require
from nodes37 import WAVE_INPUTS, decide, waves
from observe170 import Locked
from strict_match import signature_ok

ANSWERS = ("candidates.json", "references.json", *(old(b, name) for b in KNOWN
            for name in ("reference_inputs", "references")))


def truth(key, short):
    if key == NEW:
        table = check("candidates.json")["forms"]
        by_prefix = {tuple(format(row["first"][p-1], ".6f") for p in P):
                     (row["index"], row["second_r"], row["second"]) for row in table}
    else:
        table = load(old(key, "reference_inputs"))["forms"]
        by_prefix = {tuple(row["coefficients"][p-1] for p in P):
                     (row["index"], row["r"], row["coefficients"]) for row in table}
    require(len(set(map(tuple, short))) == len(short) == len(table) == len(by_prefix)
            and len(short) == KNOWN.get(key, len(short)), "Nonunique labels")
    out = []
    for stream in short:
        idx, r, a = by_prefix[tuple(stream)]
        out.append(dict(index=idx, r=float(r), x37=float(a[36]), x41=float(a[40]), x43=float(a[42])))
    return out


def controls(key, wave, labels):
    refs = (check("references.json") if key == NEW else load(old(key, "references")))["forms"]
    require(len(refs) == len(labels) == len(wave) == len(set(labels))
            and set(labels) == {w["index"] for w in wave} == {m["index"] for m in refs}, "Coverage")
    zeros, gaps, deviations, failed = {}, [], [], []
    for row in refs:
        i = row["index"]
        coarse, fine = row["searches"]
        a, b = [list(map(D, mesh["zeros"])) for mesh in (coarse, fine)]
        require(all(signature_ok(z, 4) for z in (a, b)), "Reference order")
        zeros[i] = fine["zeros"]
        gap = max(abs(x-y) for x, y in zip(a, b, strict=True))
        gaps.append(gap)
        if gap > D(".000001"):
            failed.append([i, "mesh"])
    for row in wave:
        i, triple = row["index"], row["first_three"]
        require(row["receipt"]["before"] == row["receipt"]["after"], "Wave tape")
        if not signature_ok(triple, 3):
            failed.append([i, "incomplete"])
            continue
        error = max(abs(D(str(x))-D(y)) for x, y in zip(triple, zeros[i][:3], strict=True))
        deviations.append(error)
        if error >= D(".001"):
            failed.append([i, "wave"])
    return zeros, dict(mesh_max=str(max(gaps)), wave_max=str(max(deviations)), failures=failed)


def control(job):
    prefix, r, x = job
    return Locked([*prefix, x], r, 538105).roots(8, 4)


def reveal(workers, write):
    names = ("reveal.py", "fits.json", "prefixes.json", "forecasts.json", "endpoint_fourths.json",
             "nodes37.py", *WAVE_INPUTS, *ANSWERS)
    src = pins(*names)
    require(set(check("forecasts.json")["panels"]) == set(check("endpoint_fourths.json")["panels"])
            == set(BANDS), "Seal predictions first")
    inputs = check("prefixes.json")["panels"]
    fits = check("fits.json")["panels"]
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for key in BANDS:
            targets = truth(key, inputs[key])
            wave = waves(key)
            refs, health = controls(key, wave, [t["index"] for t in targets])
            jobs = [(p, f["r"], t["x37"]) for p, f, t in
                    zip(inputs[key], fits[key], targets, strict=True)]
            measured = list(pool.map(control, jobs))
            pairs = decide([w["first_three"] for w in wave], [z[:3] for z in measured])
            rows = [dict(**t, fourth=refs[t["index"]][3], measured=z)
                    for t, z in zip(targets, measured, strict=True)]
            out[key] = dict(rows=rows, measured=pairs, checks=health)
            print(key, health, flush=True)
    finish("answers.json", src, write, panels=out)


if __name__ == "__main__":
    args = options(__doc__)
    reveal(args.workers, args.write)
