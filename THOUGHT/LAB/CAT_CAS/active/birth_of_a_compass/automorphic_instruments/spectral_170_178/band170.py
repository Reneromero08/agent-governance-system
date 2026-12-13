"""Split the published tail and calculate wave and direct Mellin readings.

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
from dataclasses import replace
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent/"spectral_160_170"))
import panel160 as prior
from panel160 import (PRIMES, RULES, BoundedContour, digest, load, old,
                      previous, record, require)

COUNT = 109
SEEDS, STREAMS, FULL, WAVES, REF = (HERE/(k+".json") for k in
                                    ("seeds", "streams", "reference_inputs", "waves", "references"))


def pins(*names):
    return {n: digest(HERE/n) for n in names}


def sources():
    return pins("PROTOCOL.md", "band170.py", "../inputs.json", "../inputs.py",
                "../spectral_160_170/panel160.py", "../spectral_160_170/seeds.json",
                "../spectral_160_170/reference_inputs.json", "../spectral_140_150/acquire.py",
                "../spectral_120_130/continue_band.py", "../spectral_60_70/accurate_wave.py",
                "../hardening/strict_match.py", "../hardening/collocation.py",
                "../five_prime_validation/mellin_reference.py", "../five_prime_validation/cohort.py",
                "../five_prime_validation/reference.py", "../apparatus.py")


def capture(source, write):
    release = load(old.DATA)
    chunks = [(source/name).read_bytes() for name in old.RANGES]
    require([old.hash_bytes(x) for x in chunks] == release["range_sha256"], "Release drift")
    rows, ids = [], []
    for line in b"".join(chunks).splitlines()[:-1]:
        label, level, radius, odd, fricke, raw = line.split(b":", 5)
        if level != b"1":
            continue
        i = int(label.split(b".")[3])
        ids.append(i)
        r = radius.decode("ascii")
        if odd != b"1" or not 170 <= Decimal(r) < 178:
            continue
        coeff = json.loads(raw, parse_float=str, parse_int=str)
        require(fricke == b"1" and len(coeff) == 1000 and Decimal(coeff[0]) == 1, "Bad form")
        rows.append(dict(index=i, r=r, coefficients=coeff[:256], row_sha256=old.hash_bytes(line)))
    rows.sort(key=lambda x: x["index"])
    require(sorted(ids) == list(range(1, 2203)) and len(rows) == COUNT and
            rows[0]["index"] > max(x["index"] for x in load(prior.SEEDS)["forms"]), "Panel")
    meta = dict(sources=sources(), slices=release["range_sha256"], band=[170, 178],
                release=release["arithmetic_release"])
    order = np.random.default_rng(538081).permutation(COUNT)
    streams = [[rows[i]["coefficients"][p-1] for p in PRIMES] for i in order]
    require(len(set(map(tuple, streams))) == COUNT and PRIMES[10] == 31, "Stream ambiguity")
    record(STREAMS, dict(**meta, primes=PRIMES, streams=streams), write)
    record(SEEDS, dict(**meta, forms=[dict(index=x["index"], r=x["r"]) for x in rows]), write)
    record(FULL, dict(**meta, forms=rows, benchmark=load(prior.FULL)["benchmark"]), write)


def wave(packet, workers):
    grid = np.linspace(0., 3.75, 2049)
    fit = old.WaveFit.build((.58, .66), 64, 208, 1.50, 1216, grid)
    fit = replace(fit, contour=BoundedContour.build(1.50, 1216))
    rng = np.random.default_rng(538082)
    order = rng.permutation(COUNT).tolist()
    forms = packet["forms"]
    samples = workers.map(fit.profile, (float(forms[j]["r"]) for j in order))
    rows = []
    for k, (j, (profile, diag)) in enumerate(zip(order, samples, strict=True), 1):
        scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
        decoded, receipt = previous.borrow(profile*scale, rng)
        roots = old.scan(old.series_task(grid, decoded), 3)
        rows.append(dict(index=forms[j]["index"], receipt=receipt, first_three=roots, fit=diag))
        if k % 10 == 0:
            print(f"Wave {k}/{COUNT}", flush=True)
    return dict(forms=rows)


def direct(packet, workers, gp):
    info = subprocess.run([gp, "--version"], capture_output=True, text=True, check=True)
    version = (info.stdout+info.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "Expected PARI/GP 2.17.3")
    operation = partial(prior.direct, gp)
    controls = list(workers.map(operation, packet["benchmark"]))
    rows = []
    for k, row in enumerate(workers.map(operation, packet["forms"]), 1):
        rows.append(row)
        if k % 10 == 0:
            print(f"Mellin {k}/{COUNT}", flush=True)
    return dict(forms=rows, benchmark=controls, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "wave", "reference"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--gp", default="gp")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.stage == "capture":
        capture(args.source, args.write)
    else:
        is_wave = args.stage == "wave"
        src, output = (SEEDS, WAVES) if is_wave else (FULL, REF)
        frozen = digest(src)
        data = load(src)
        require(data["sources"] == sources() and len(data["forms"]) == COUNT, "Source drift")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            result = wave(data, pool) if is_wave else direct(data, pool, args.gp)
        require(frozen == digest(src) and data["sources"] == sources(), "Input drift")
        record(output, dict(**result, inputs_sha256=frozen, sources=sources()), args.write)
