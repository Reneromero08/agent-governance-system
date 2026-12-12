"""Independent streams, wave fits and direct zeros for the 160-170 validation panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate_band.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 check reciprocal matches on fresh observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite held-out Maass panel
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "spectral_150_160"
sys.path.insert(1, str(PRIOR))
import cohort_check as prior
from cohort_check import old
from accurate_wave import Contour
from acquire import PRIMES, digest, load, previous, record, require
from mellin_reference import search

STATES = 126
GRID = np.linspace(0., 3.75, 2049)
SEEDS, INPUTS, FULL, WAVES, REF = (HERE / (k+".json") for k in
                                     ("seeds", "streams", "reference_inputs", "waves", "references"))
RULES = ((192, 104, 38, 264, 40), (208, 120, 42, 288, 48))


def sources():
    return dict(previous=prior.sources(), code=digest(Path(__file__)), plan=digest(HERE/"PROTOCOL.md"),
                policy=digest(PRIOR/"transfer_policy.py"), matching=digest(PRIOR/"ambiguity.py"))


def order():
    return np.random.default_rng(538069).permutation(STATES)


def capture(source, write):
    meta = load(old.DATA)
    chunks = [(source/name).read_bytes() for name in old.RANGES]
    require([old.hash_bytes(c) for c in chunks] == meta["range_sha256"], "Release drift")
    rows, ids, beyond = [], [], False
    for line in b"".join(chunks).splitlines()[:-1]:
        label, level, r, odd, fricke, raw = line.split(b":", 5)
        if level != b"1":
            continue
        i = int(label.split(b".")[3])
        ids.append(i)
        radius = r.decode("ascii")
        beyond |= odd == b"1" and Decimal(radius) >= 170
        if odd != b"1" or not 160 <= Decimal(radius) < 170:
            continue
        co = json.loads(raw, parse_float=str, parse_int=str)
        require(fricke == b"1" and len(co) == 1000 and Decimal(co[0]) == 1, "Malformed input")
        rows.append(dict(index=i, r=radius, coefficients=co[:256], row_sha256=old.hash_bytes(line)))
    rows.sort(key=lambda x: x["index"])
    require(beyond and sorted(ids) == list(range(1, 2203)) and len(rows) == STATES and
            rows[0]["index"] > max(x["index"] for x in load(prior.SEEDS)["forms"]), "Cohort mismatch")
    info = dict(sources=sources(), release=meta["arithmetic_release"], slices=meta["range_sha256"])
    streams = [[rows[i]["coefficients"][p-1] for p in PRIMES] for i in order()]
    record(INPUTS, dict(**info, primes=PRIMES, streams=streams), write)
    record(SEEDS, dict(**info, forms=[dict(index=x["index"], r=x["r"]) for x in rows]), write)
    record(FULL, dict(**info, forms=rows, benchmark=load(prior.FULL)["benchmark"]), write)


class BoundedContour(Contour):
    """Limit transient arrays without changing any nodes or quadrature weights."""
    def scaled_k(self, args, r):
        x, gather = np.unique(args.ravel(), return_inverse=True)
        result = np.concatenate([Contour.scaled_k(self, x[i:i+8192], r)
                                 for i in range(0, len(x), 8192)])
        return result[gather].reshape(args.shape)


def wave(packet, pool):
    fit = old.WaveFit.build((.58, .66), 60, 192, 1.50, 1088, GRID)
    fit = replace(fit, contour=BoundedContour.build(1.50, 1088))
    rng = np.random.default_rng(538070)
    seq = rng.permutation(STATES).tolist()
    forms = packet["forms"]
    results = [None]*STATES
    profiles = pool.map(fit.profile, (float(forms[j]["r"]) for j in seq))
    for k, (j, (samples, diag)) in enumerate(zip(seq, profiles, strict=True), 1):
        scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
        packet, receipt = previous.borrow(samples*scale, rng)
        roots = old.scan(old.series_task(GRID, packet), 3)
        results[j] = dict(index=forms[j]["index"], receipt=receipt, first_three=roots, fit=diag)
        if k % 20 == 0:
            print(f"Wave {k}/{STATES}", flush=True)
    return dict(forms=results, order=seq)


def direct(gp, form):
    searches = [search(gp, form, rules) for rules in RULES]
    x, y = (q["zeros"] for q in searches)
    require(len(x) == len(y) == 4, "Incomplete reference")
    gap = max(abs(Decimal(i)-Decimal(j)) for i, j in zip(x, y, strict=True))
    row = dict(index=form["index"], searches=searches, mesh_gap=str(gap))
    if "published" in form:
        row["published_gap"] = str(max(abs(Decimal(i)-Decimal(j))
                                   for i, j in zip(y, form["published"], strict=True)))
    return row


def reference(packet, pool, gp):
    check = subprocess.run([gp, "--version"], capture_output=True, text=True, check=True)
    version = (check.stdout+check.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "Use PARI/GP 2.17.3")
    operation = partial(direct, gp)
    controls = list(pool.map(operation, packet["benchmark"]))
    require(len(controls) == 4 and all(Decimal(x["published_gap"]) <= previous.AGREEMENT
                                        for x in controls), "Benchmark drift")
    results = []
    for k, row in enumerate(pool.map(operation, packet["forms"]), 1):
        results.append(row)
        if k % 20 == 0:
            print(f"Mellin {k}/{STATES}", flush=True)
    return dict(forms=results, benchmark=controls, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "wave", "reference"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--gp", default="gp")
    parser.add_argument("--workers", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.stage == "capture":
        capture(args.source, args.write)
    else:
        is_wave = args.stage == "wave"
        inputs, output = (SEEDS, WAVES) if is_wave else (FULL, REF)
        frozen = digest(inputs)
        data = load(inputs)
        require(data["sources"] == sources() and len(data["forms"]) == STATES, "Input drift")
        with ThreadPoolExecutor(max_workers=args.workers) as workers:
            out = wave(data, workers) if is_wave else reference(data, workers, args.gp)
        require(frozen == digest(inputs) and data["sources"] == sources(), "Source drift")
        record(output, dict(**out, inputs_sha256=frozen, sources=sources()), args.write)
