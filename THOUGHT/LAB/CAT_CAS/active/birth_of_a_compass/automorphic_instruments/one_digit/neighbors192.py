"""Scan both sides of each rejected pairing at one hundred times finer spacing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B neighbors192.py extend --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize_scalar

from extra192 import P, check, finish, options, pins, require
from digitbase import micro
from reference192 import SCAN, OFFSET, Shifted, hecke

STEP = 1/40000


def fine(grid, center):
    positions = (center-OFFSET)+STEP*np.arange(-160, 161)
    y = [grid.fit(z)[0] for z in positions]
    candidates = []
    for j in range(1, len(y)-1):
        if y[j] > min(y[j-1], y[j+1]):
            continue
        start = float(positions[j])
        fit = minimize_scalar(lambda d: grid.fit(start+d)[0], method="bounded",
                              bounds=(-STEP, STEP), options={"xatol": 1e-14})
        require(fit.success, "Local search")
        u = float(start+fit.x)
        r, error, x = grid.improve(u)
        candidates.append(dict(start=u+OFFSET, r=r, residual=error, hecke=hecke(x),
                               coefficients=x.tolist()))
    return candidates


def gap(a, b):
    return max(abs(x-y) for x, y in zip(a, b, strict=True))


def region(a, b, record, known):
    center = (record["r"]+record["second_r"])/2
    first, second = (fine(g, center) for g in (a, b))
    left = [[j for j, y in enumerate(second) if abs(x["r"]-y["r"]) <= 1e-6] for x in first]
    added, rejected, used = [], [], set()
    for i, x in enumerate(first):
        if len(left[i]) != 1 or sum(left[i][0] in arr for arr in left) != 1:
            rejected.append(dict(grid=1, offset=i, reasons=["no unique counterpart"]))
            continue
        j = left[i][0]
        y = second[j]
        used.add(j)
        r, s = x["r"], y["r"]
        delta = gap(x["coefficients"], y["coefficients"])
        h = max(x["hecke"], y["hecke"])
        failed = [name for name, bad in [
            ("band", not (192 <= r < 194 and 192 <= s < 194)),
            ("window", max(abs(r-center), abs(s-center)) > .004),
            ("residual", max(x["residual"], y["residual"]) > 1e-6),
            ("coefficient", delta > 1e-5), ("Hecke", h > 1e-5),
            ("duplicate", any(abs(r-t["r"]) <= 1e-7 for t in known+added))] if bad]
        if failed:
            rejected.append(dict(grid=1, offset=i, paired=j, reasons=failed))
            continue
        added.append(dict(start=x["start"], r=r, second_r=s, first_residual=x["residual"],
                          second_residual=y["residual"], coefficient_gap=delta, hecke=h,
                          index=len(known)+len(added)+1, first=x["coefficients"], second=y["coefficients"]))
    rejected.extend(dict(grid=2, offset=j, reasons=["unassigned"]) for j in range(len(second)) if j not in used)
    separation = difference = None
    if len(added) == 2:
        separation = abs(added[0]["r"]-added[1]["r"])
        difference = gap(added[0]["first"], added[1]["first"])
    count_ok = len(first) == len(second) == len(added) == 2 and not rejected
    return added, dict(center=center, first=first, second=second, rejected=rejected,
                       separation=separation, difference=difference, added=[x["index"] for x in added],
                       passed=count_ok and difference > 1)


def run(args):
    links = ("neighbors192.py", "reference192.py", *SCAN, "t192_catalogue.json")
    src = pins(*links)
    original = check("t192_catalogue.json")
    cases = original["rejected"]
    require(len(cases) == 2, "Unexpected panel")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        a = Shifted((.63, .70), 66, 156, 1.532, 224, pool)
        b = Shifted((.65, .72), 65, 172, 1.537, 248, pool)
        forms, regions = [], []
        for row in cases:
            new, report = region(a, b, row, original["forms"]+forms)
            regions.append(report)
            forms.extend(new)
            print("Added", report["added"], "gap", report["separation"], "change", report["difference"],
                  "other", report["rejected"], flush=True)
    failed = [z for region_ in regions for z in region_["rejected"]]
    finish("catalogue.json", src, args.write, forms=forms, regions=regions, rejected=failed,
           minima=len(forms)+len(failed), passed=all(u["passed"] for u in regions))
    if forms:
        src = pins(*links, "catalogue.json", "t192_public.json")
        order = np.random.default_rng(538174).permutation(len(forms))
        packets = [[micro(forms[j]["first"][p-1]) for p in P] for j in order]
        all_inputs = packets+check("t192_public.json")["packets"]
        require(len(set(map(tuple, all_inputs))) == len(all_inputs), "Repeated packet")
        finish("public.json", src, args.write, primes=P, packets=packets)
        finish("seeds.json", src, args.write, forms=[
            dict(index=f["index"], r=format(f["r"], ".6f")) for f in forms])


if __name__ == "__main__":
    run(options(__doc__, ("extend",)))
