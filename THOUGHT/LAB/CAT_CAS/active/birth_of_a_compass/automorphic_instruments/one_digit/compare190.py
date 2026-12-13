"""Run the same independent integrations and shuffled comparison wave on the next panel.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B compare190.py wave --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose one decimal before observing its value
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
import subprocess

import numpy as np

from band190 import check, finish, options, pins, require
import band170 as earlier
from mellin_reference import search
from strict_match import root_scan

LINKS = ("compare190.py", "../spectral_160_170/panel160.py", "../spectral_60_70/accurate_wave.py",
         "../hardening/collocation.py", "../spectral_140_150/acquire.py", "../hardening/strict_match.py",
         "../apparatus.py", "../five_prime_validation/mellin_reference.py",
         "../five_prime_validation/reference.py")
RULES = ((192, 104, 38, 320, 128), (208, 120, 42, 352, 192))


def wave(pool, write):
    frozen = pins(*LINKS, "seeds.json")
    seeds = check("seeds.json")["forms"]
    require(all(set(s) == {"index", "r"} for s in seeds), "Seed shape")
    grid = np.linspace(0., 3.75, 2049)
    fit = earlier.old.WaveFit.build((.58, .66), 64, 208, 1.50, 1216, grid)
    fit = replace(fit, contour=earlier.BoundedContour.build(1.50, 1216))
    rng = np.random.default_rng(538164)
    order = rng.permutation(len(seeds))
    samples = pool.map(fit.profile, (float(seeds[j]["r"]) for j in order))
    forms = []
    for k, (j, (profile, diag)) in enumerate(zip(order, samples, strict=True), 1):
        gain = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
        packet, receipt = earlier.previous.borrow(profile*gain, rng)
        triple = root_scan(earlier.old.series_task(grid, packet), count=3,
                           spacing=1/128, start=1/128, stop=12.)
        forms.append(dict(index=seeds[j]["index"], receipt=receipt, first_three=triple, fit=diag))
        if k % 5 == 0:
            print("Fresh waves", k, flush=True)
    finish("waves.json", frozen, write, forms=forms)


def integrate(gp, row):
    return dict(index=row["index"], searches=[search(gp, row, rule) for rule in RULES])


def direct(pool, gp, write):
    src = pins(*LINKS, "catalogue.json")
    run = subprocess.run([gp, "--version"], check=True, text=True, capture_output=True)
    ver = (run.stdout+run.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in ver, "GP version changed")
    entries = check("catalogue.json")["forms"]
    require(all(len(row["second"]) == 47 for row in entries), "Coefficient limit")
    jobs = [dict(index=row["index"], r=str(row["second_r"]),
                 coefficients=[str(y) for y in row["second"]]+["0"]*209) for row in entries]
    forms = []
    for n, result in enumerate(pool.map(partial(integrate, gp), jobs if write else jobs[::-1]), 1):
        forms.append(result)
        if n % 5 == 0:
            print("Direct integrations", n, flush=True)
    finish("direct.json", src, write, version=ver, last_term=47, forms=forms if write else forms[::-1])


if __name__ == "__main__":
    args = options(__doc__, ("wave", "direct"))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "wave":
            wave(pool, args.write)
        else:
            direct(pool, args.gp, args.write)
