"""Prepare stripped inputs and the two independent numerical comparison channels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B readers41.py split --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from math import pi
import subprocess

import numpy as np

from base41 import KNOWN, PRIOR, NEW, P, check, finish, folder, load, options, pins, require
import band170 as earlier

LINKS = ("readers41.py", "../spectral_160_170/panel160.py",
         "../spectral_60_70/accurate_wave.py", "../hardening/collocation.py",
         "../spectral_140_150/acquire.py", "../hardening/strict_match.py",
         "../apparatus.py", "../five_prime_validation/mellin_reference.py",
         "../five_prime_validation/reference.py")


def split(write):
    extra = ["candidates.json", "../hidden_37/candidates.json"]
    frozen = pins("readers41.py", *extra, *(folder(k)+"streams.json" for k in KNOWN))
    panels = {}
    for k, n in KNOWN.items():
        data = load(folder(k)+"streams.json")
        require(tuple(data["primes"][:12]) == P and len(data["streams"]) == n, "Panel")
        panels[k] = [s[:12] for s in data["streams"]]
    for k, seed in ((PRIOR, 538111), (NEW, 538112)):
        fresh = (load(folder(k)+"candidates.json") if k == PRIOR else check("candidates.json"))["forms"]
        require(len(fresh) == 28 if k == PRIOR else len(fresh) >= 10, "Small panel")
        permutation = np.random.default_rng(seed).permutation(len(fresh))
        panels[k] = [[format(fresh[j]["first"][p-1], ".6f") for p in P] for j in permutation]
    packets = [tuple(x) for panel in panels.values() for x in panel]
    require(len(set(packets)) == len(packets) and all(len(p) == 12 for p in packets), "Packets")
    finish("prefixes.json", frozen, write, primes=P, panels=panels)
    finish("seeds.json", pins("readers41.py", "candidates.json"), write,
           forms=[dict(index=s["index"], r=format(s["r"], ".6f"))
                  for s in check("candidates.json")["forms"]])


def wave(pool, write):
    frozen = pins(*LINKS, "seeds.json")
    seeds = check("seeds.json")["forms"]
    require(all(set(s) == {"index", "r"} for s in seeds), "Seed shape")
    grid = np.linspace(0., 3.75, 2049)
    fit = earlier.old.WaveFit.build((.58, .66), 64, 208, 1.50, 1216, grid)
    fit = replace(fit, contour=earlier.BoundedContour.build(1.50, 1216))
    rng = np.random.default_rng(538113)
    order = rng.permutation(len(seeds))
    samples = pool.map(fit.profile, (float(seeds[j]["r"]) for j in order))
    forms = []
    for k, (j, (profile, diag)) in enumerate(zip(order, samples, strict=True), 1):
        gain = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
        packet, receipt = earlier.previous.borrow(profile*gain, rng)
        triple = earlier.old.scan(earlier.old.series_task(grid, packet), 3)
        forms.append(dict(index=seeds[j]["index"], receipt=receipt, first_three=triple, fit=diag))
        if k % 5 == 0:
            print("Fresh waves", k, flush=True)
    finish("waves.json", frozen, write, forms=forms)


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
    for k, result in enumerate(pool.map(partial(earlier.prior.direct, gp), inputs), 1):
        forms.append(result)
        if k % 5 == 0:
            print("Fresh direct references", k, flush=True)
    finish("references.json", frozen, write, version=version, last_term=last, forms=forms)


if __name__ == "__main__":
    args = options(__doc__, ("split", "wave", "reference"))
    with ThreadPoolExecutor(max_workers=args.workers) as workers:
        if args.stage == "split":
            split(args.write)
        elif args.stage == "wave":
            wave(workers, args.write)
        else:
            direct(workers, args.gp, args.write)
