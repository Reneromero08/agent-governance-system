"""Split the new panel and independently reconstruct the two comparison views.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adjudicate.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 dynamic allocation of prime observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: shared catalogue and supplied model
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "spectral_130_140"
sys.path.insert(1, str(PRIOR))
import panel as base
from panel import (DATA, RANGES, WaveFit, digest, hash_bytes, load, previous,
                   record, require)
from strict_match import root_scan, series_task

STATES = 112
PRIMES = base.PRIMES[:16]
SEEDS = HERE / "seeds.json"
OBSERVATIONS = HERE / "streams.json"
FULL = HERE / "reference_inputs.json"
WAVES = HERE / "waves.json"
REFERENCES = HERE / "references.json"
GRID = previous.FINE_GRID


def sources():
    return dict(prior=base.sources(), protocol=digest(HERE / "PROTOCOL.md"),
                panel=digest(Path(__file__)))


def scan(task, count=4):
    return root_scan(task, spacing=1/32, start=1/32, count=count, stop=12.)


def capture(directory, write):
    catalogue = load(DATA)
    parts = [(directory/name).read_bytes() for name in RANGES]
    require([hash_bytes(part) for part in parts] == catalogue["range_sha256"],
            "Source slices changed")
    ids, forms = [], []
    for line in b"".join(parts).splitlines()[:-1]:
        label, level, r, parity, fricke, data = line.split(b":", 5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        ids.append(index)
        radius = r.decode("ascii")
        if parity != b"1" or not 140 <= Decimal(radius) < 150:
            continue
        values = json.loads(data, parse_float=str, parse_int=str)
        require(fricke == b"1" and len(values) == 1000 and Decimal(values[0]) == 1,
                f"Bad catalogue row {index}")
        forms.append(dict(index=index, r=radius, row_sha256=hash_bytes(line),
                          coefficients=values[:256]))
    forms.sort(key=lambda f: f["index"])
    require(sorted(ids) == list(range(1, 2203)) and len(forms) == STATES and
            forms[0]["index"] > max(x["index"] for x in load(base.SEEDS)["forms"]),
            "Unexpected or overlapping cohort")
    info = dict(sources=sources(), band=[140, 150], release=catalogue["arithmetic_release"],
                slices=catalogue["range_sha256"])
    seeds = [dict(index=x["index"], r=x["r"]) for x in forms]
    order = np.random.default_rng(538039).permutation(STATES).tolist()
    streams = [[forms[i]["coefficients"][p-1] for p in PRIMES] for i in order]
    record(SEEDS, dict(**info, forms=seeds), write)
    record(OBSERVATIONS, dict(**info, primes=PRIMES, streams=streams), write)
    record(FULL, dict(**info, forms=forms, benchmark=load(base.FULL)["benchmark"]), write)


def wave(packet, workers):
    fit = WaveFit.build((.58, .66), 48, 160, 1.50, 896, GRID)
    rng = np.random.default_rng(538040)
    order = rng.permutation(STATES).tolist()
    rows = packet["forms"]
    result = [None]*STATES
    with ThreadPoolExecutor(max_workers=workers) as pool:
        profiles = pool.map(fit.profile, (float(rows[i]["r"]) for i in order))
        for k, (i, (profile, diagnostics)) in enumerate(zip(order, profiles, strict=True), 1):
            scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
            y, receipt = previous.borrow(profile*scale, rng)
            roots = scan(series_task(GRID, y), 3)
            result[i] = dict(index=rows[i]["index"], first_three=roots,
                             fit=diagnostics, receipt=receipt)
            if k % 16 == 0:
                print(f"Wave {k}/{STATES}", flush=True)
    return dict(forms=result, order=order)


def reference(packet, workers, gp):
    check = subprocess.run([gp, "--version"], capture_output=True, text=True, check=True)
    version = (check.stdout+check.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "Use PARI/GP 2.17.3")
    operation = partial(base.direct, gp)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        controls = list(pool.map(operation, packet["benchmark"]))
        require(len(controls) == 4 and all(x["valid"] and
                Decimal(x["published_max_error"]) <= previous.AGREEMENT for x in controls),
                "Benchmark drift")
        for k, row in enumerate(pool.map(operation, packet["forms"]), 1):
            rows.append(row)
            if k % 16 == 0:
                print(f"Direct reference {k}/{STATES}", flush=True)
    return dict(forms=rows, benchmark=controls, version=version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "wave", "reference"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--gp", default="gp")
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.stage == "capture":
        require(args.source is not None, "Supply source slices")
        capture(args.source, args.write)
    else:
        is_wave = args.stage == "wave"
        data, path = (SEEDS, WAVES) if is_wave else (FULL, REFERENCES)
        frozen = digest(data)
        packet = load(data)
        require(packet["sources"] == sources() and len(packet["forms"]) == STATES, "Input drift")
        out = wave(packet, args.workers) if is_wave else reference(packet, args.workers, args.gp)
        require(frozen == digest(data) and sources() == packet["sources"], "Source drift")
        record(path, dict(**out, inputs_sha256=frozen, sources=sources()), args.write)
