"""Capture the fresh panel, wave readings and direct reference roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B probe.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate wave, arithmetic and reference instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite comparison of level-one Maass forms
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
PRIOR = HERE.parent / "spectral_120_130"
sys.path.insert(1, str(PRIOR))
import continue_band as previous
from accurate_wave import WaveFit, readout
from cohort import record
from inputs import DATA, RANGES, hash_bytes, require
from mellin_reference import AGREEMENT, search
from run_transfer import digest, load

STATES = 101
BUDGETS = (13, 16, 19)
PRIMES = previous.PRIMES[:max(BUDGETS)]
ARITHMETIC = HERE / "prime_inputs.json"
SEEDS = HERE / "seeds.json"
FULL = HERE / "reference_inputs.json"
WAVES = HERE / "waves.json"
REFERENCES = HERE / "references.json"
RULES = ((160, 80, 32, 224, 40), (192, 96, 36, 248, 48))


def sources():
    return dict(prior=previous.sources(), protocol=digest(HERE / "PROTOCOL.md"),
                panel=digest(Path(__file__)))


def capture(directory, write):
    catalogue = load(DATA)
    parts = [(directory / name).read_bytes() for name in RANGES]
    require([hash_bytes(part) for part in parts] == catalogue["range_sha256"],
            "Catalogue slice hashes changed")
    ids, forms = [], []
    for line in b"".join(parts).splitlines()[:-1]:
        label, level, r, odd, fricke, raw = line.split(b":", 5)
        if level != b"1":
            continue
        index = int(label.split(b".")[3])
        ids.append(index)
        radius = r.decode("ascii")
        if odd != b"1" or not 130 <= Decimal(radius) < 140:
            continue
        values = json.loads(raw, parse_float=str, parse_int=str)
        require(fricke == b"1" and len(values) == 1000 and Decimal(values[0]) == 1,
                f"Invalid release row {index}")
        forms.append(dict(index=index, r=radius, row_sha256=hash_bytes(line),
                          coefficients=values[:256]))
    forms.sort(key=lambda f: f["index"])
    require(sorted(ids) == list(range(1, 2203)), "Incomplete level-one release")
    require(len(forms) == STATES and forms[0]["index"] >
            max(f["index"] for f in load(previous.FIXTURE)["forms"]), "Wrong holdout")
    metadata = dict(release=catalogue["arithmetic_release"], band=[130, 140],
                    range_sha256=catalogue["range_sha256"], sources=sources())
    seeds = [dict(index=f["index"], r=f["r"]) for f in forms]
    weights = [dict(index=f["index"], weights=[f["coefficients"][q-1] for q in PRIMES])
               for f in forms]
    require(digest(previous.REFERENCE_INPUTS) ==
            "c607fd67133f78161bcb1b1c62da6a2f30545b86ffea126b50d6ca757978a9cf",
            "Previous benchmark packet changed")
    record(SEEDS, dict(**metadata, forms=seeds), write)
    record(ARITHMETIC, dict(**metadata, forms=weights, primes=PRIMES), write)
    record(FULL, dict(**metadata, forms=forms,
                      benchmark=load(previous.REFERENCE_INPUTS)["benchmark"]), write)


def acquire_wave(packet, workers):
    grid = previous.FINE_GRID
    fit = WaveFit.build((.58, .66), 48, 160, 1.50, 896, grid)
    seed, _, check = np.random.SeedSequence(538032).spawn(3)
    rng, tape = np.random.default_rng(seed), np.random.default_rng(check)
    order = rng.permutation(STATES).tolist()
    rows = packet["forms"]
    readings = [None]*STATES
    with ThreadPoolExecutor(max_workers=workers) as pool:
        profiles = pool.map(fit.profile, (float(rows[i]["r"]) for i in order))
        for k, (i, (samples, diagnostics)) in enumerate(zip(order, profiles, strict=True), 1):
            scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
            _, roots = readout(samples, scale, grid, tape)
            readings[i] = dict(index=rows[i]["index"], fit=diagnostics, **roots)
            if k % 10 == 0 or k == STATES:
                print(f"Wave {k}/{STATES}", flush=True)
    return dict(forms=readings, order=order)


def direct(gp, row):
    searches = [search(gp, row, rule) for rule in RULES]
    first, second = (s["zeros"] for s in searches)
    require(len(first) == len(second) == 4, f"Incomplete zero list for {row['index']}")
    delta = max(abs(Decimal(a)-Decimal(b)) for a, b in zip(first, second, strict=True))
    result = dict(index=row["index"], searches=searches, max_mesh_shift=str(delta),
                  valid=delta <= AGREEMENT)
    if "published" in row:
        result["published_max_error"] = str(max(abs(Decimal(a)-Decimal(b)) for a, b in
                                             zip(second, row["published"], strict=True)))
    return result


def reference(packet, workers, gp):
    proc = subprocess.run([gp, "--version"], capture_output=True, text=True, check=True)
    version = (proc.stdout + proc.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "Use PARI/GP 2.17.3")
    operation = partial(direct, gp)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        controls = list(pool.map(operation, packet["benchmark"]))
        require(len(controls) == 4 and all(r["valid"] and
                Decimal(r["published_max_error"]) <= AGREEMENT for r in controls),
                "Published zero benchmark failed")
        for k, row in enumerate(pool.map(operation, packet["forms"]), 1):
            rows.append(row)
            if k % 10 == 0 or k == STATES:
                print(f"Direct reference {k}/{STATES}", flush=True)
    return dict(version=version, benchmark=controls, forms=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("capture", "wave", "reference"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--gp", default="gp")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.stage == "capture":
        require(args.source is not None, "Supply the release slice directory")
        capture(args.source, args.write)
    else:
        is_wave = args.stage == "wave"
        inputs, output = (SEEDS, WAVES) if is_wave else (FULL, REFERENCES)
        seal = digest(inputs)
        packet = load(inputs)
        require(packet["sources"] == sources() and len(packet["forms"]) == STATES, "Input drift")
        result = (acquire_wave(packet, args.workers) if is_wave
                  else reference(packet, args.workers, args.gp))
        require(digest(inputs) == seal and packet["sources"] == sources(), "Sources changed")
        record(output, dict(**result, inputs_sha256=seal, sources=packet["sources"]), args.write)
