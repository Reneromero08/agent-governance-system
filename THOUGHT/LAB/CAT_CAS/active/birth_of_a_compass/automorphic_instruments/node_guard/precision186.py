"""Post-score precision study with the radius inferred from each modified packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B precision186.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from unittest.mock import patch

import numpy as np

from guardbase import P, check, finish, options, pins, require
from profiles import SOURCE, infer, radius
from window import fit_local
from design import STEPS, both, factor, kernel

METHODS = ("six", "seven", "select", "first")


def fit(x):
    anchor, _, _ = radius(x)
    estimate = fit_local(x, anchor, 224, 8)
    return dict(r=estimate["r"], x47=estimate["raw"][2])


def strongest(x, estimated):
    # Rank sensitivity to the 12 measured inputs at fixed estimated r.
    # The full fit below still recomputes r whenever a digit changes.
    r = estimated["r"]
    u = np.log(2*np.pi*41/r)+np.asarray(STEPS)/100
    column = both(kernel(u, r)[0])

    def solve(a):
        block = column@factor(a)[0]
        sites = np.column_stack((u, block[:, 1:3], np.zeros(len(u)), -block[:, 0]))
        return infer(a[0], r, sites)["raw"][2]

    require(abs(solve(x)-estimated["x47"]) < 1e-7, "Site arithmetic")
    response = [abs(solve(x+delta)-solve(x-delta)) for delta in .5e-6*np.eye(len(x))]
    return int(np.argmax(response))


def read(pair):
    low, high = pair
    coarse = fit(low)
    j = strongest(low, coarse)
    result = dict(six=coarse, seven=fit(high), prime=int(P[j]))
    for method, coord in (("select", j), ("first", 0)):
        packet = low.copy()
        packet[coord] = high[coord]
        if packet[coord] == low[coord]:
            result[method] = coarse
        elif method == "first" and j == 0:
            result[method] = result["select"]
        else:
            result[method] = fit(packet)
    return result


def packets(forms, grid):
    return [tuple(np.array([float(format(f[grid][p-1], f".{d}f")) for p in P]) for d in (6, 7))
            for f in forms]


def run(args):
    src = pins("precision186.py", "window.py", *SOURCE, "t186_candidates.json",
               "t186_labels.json", "t186_fits.json", "t186_prefixes.json", "t186_results.json")
    forms = check("t186_candidates.json")["forms"]
    first, second = [packets(forms, s) for s in ("first", "second")]
    counts = [sum(int(np.count_nonzero(a[j] != b[j])) for a, b in zip(first, second, strict=True))
              for j in (0, 1)]
    jobs = first+second
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with patch("builtins.open", side_effect=ValueError("Unexpected read")), \
                patch("io.open", side_effect=ValueError("Unexpected read")):
            out = list(pool.map(read, jobs if args.write else jobs[::-1]))
    if not args.write:
        out.reverse()
    labels = {t["index"]: t for t in check("t186_labels.json")["forms"]}
    old = {tuple(map(float, p)): f["wide"]["raw"][2]
           for p, f in zip(check("t186_prefixes.json")["packets"], check("t186_fits.json")["rows"],
                           strict=True)}
    require(all(old[tuple(x)] == entry["six"]["x47"] for (x, _), entry in zip(first, out)),
            "Base predictions changed")
    records = {}
    print("Disagreements", counts)
    for source, truth, rows in (("first", "second", out[:len(forms)]),
                                ("second", "first", out[len(forms):])):
        metrics = {}
        for method in METHODS:
            gaps = [abs(t[method]["x47"]-labels[f["index"]][truth]["value"])
                    for f, t in zip(forms, rows, strict=True)]
            metrics[method] = dict(maximum=max(gaps), median=median(gaps),
                                   at_003=sum(x <= .003 for x in gaps), at_01=sum(x <= .01 for x in gaps))
        chosen = dict(sorted(Counter(str(t["prime"]) for t in rows).items()))
        print(source, metrics, chosen)
        records[source] = dict(target_grid=truth, rows=rows, metrics=metrics, chosen=chosen)
    finish("precision186.json", src, args.write, grids=records, disagreements=counts,
           status="Exploratory remeasurements. Grids describe the same 30 candidates.")


if __name__ == "__main__":
    run(options(__doc__))
