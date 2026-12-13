"""Prepare stripped inputs and the two independent numerical comparison channels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B streams186.py split --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from math import pi
import subprocess

import numpy as np

from band186 import P, check, finish, options, pins, require
from labels47 import compare, grid
import band170 as earlier
from mellin_reference import search
from strict_match import root_scan

LINKS = ("streams186.py", "../hidden_41/labels47.py", "../spectral_160_170/panel160.py",
         "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py",
         "../spectral_140_150/acquire.py", "../hardening/strict_match.py",
         "../apparatus.py", "../five_prime_validation/mellin_reference.py",
         "../five_prime_validation/reference.py")


def split(write):
    frozen = pins("streams186.py", "candidates.json")
    rows = check("candidates.json")["forms"]
    n = len(rows)
    require(n >= 10 and all(186 <= t["r"] < 188 for t in rows), "Eligibility")
    perm = np.random.default_rng(538141).permutation(n)
    inputs = [[format(rows[i]["first"][p-1], ".6f") for p in P] for i in perm]
    require(len(set(map(tuple, inputs))) == n, "Duplicate")
    finish("prefixes.json", frozen, write, primes=P, packets=inputs)
    finish("seeds.json", frozen, write, forms=[
        dict(index=t["index"], r=format(t["r"], ".6f")) for t in rows])


def labels(pool, write):
    frozen = pins(*LINKS, "candidates.json", "fits.json")
    rows = check("candidates.json")["forms"]
    require(len(check("fits.json")["rows"]) == len(rows), "Freeze before extending labels")
    a = grid((.59, .67), 64, 160, 1.531, 1344)
    b = grid((.61, .69), 63, 182, 1.52, 1472)
    order = rows if write else rows[::-1]
    values = list(pool.map(compare, [(r, a, b) for r in order]))
    finish("labels.json", frozen, write, forms=values if write else values[::-1])


def wave(pool, write):
    frozen = pins(*LINKS, "seeds.json")
    seeds = check("seeds.json")["forms"]
    require(all(set(s) == {"index", "r"} for s in seeds), "Seed shape")
    grid = np.linspace(0., 3.75, 2049)
    fit = earlier.old.WaveFit.build((.58, .66), 64, 208, 1.50, 1216, grid)
    fit = replace(fit, contour=earlier.BoundedContour.build(1.50, 1216))
    rng = np.random.default_rng(538142)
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
    runs = [search(gp, row, (*rule[:4], spacing)) for rule, spacing in
            zip(earlier.RULES, (128, 192), strict=True)]
    return dict(index=row["index"], searches=runs)


def direct(pool, gp, write):
    frozen = pins(*LINKS, "candidates.json")
    v = subprocess.run([gp, "--version"], check=True, text=True, capture_output=True)
    version = (v.stdout+v.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in version, "GP version changed")
    rows = check("candidates.json")["forms"]
    # Each GP integrand has y >= 1. The older interface always takes 256
    # entries, but its largest argument cutoff 288 never reaches term 46.
    last = int(max(rule[3] for rule in earlier.RULES)/(2*pi))
    require(last == 45 and all(len(s["second"]) == last for s in rows), "GP cutoff")
    inputs = [dict(index=s["index"], r=str(s["second_r"]),
                   coefficients=[str(x) for x in s["second"]]+["0"]*(256-last)) for s in rows]
    forms = []
    for k, result in enumerate(pool.map(partial(integrate, gp), inputs), 1):
        forms.append(result)
        if k % 5 == 0:
            print("Fresh direct references", k, flush=True)
    finish("references.json", frozen, write, version=version, last_term=last, forms=forms)


if __name__ == "__main__":
    args = options(__doc__, ("split", "wave", "reference", "labels"))
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        if args.stage == "split":
            split(args.write)
        elif args.stage == "wave":
            wave(workers, args.write)
        elif args.stage == "labels":
            labels(workers, args.write)
        else:
            direct(workers, args.gp, args.write)
