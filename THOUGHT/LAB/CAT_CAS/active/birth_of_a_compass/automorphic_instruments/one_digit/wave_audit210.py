"""Separate Fourier truncation from integration density in the failed wave comparator.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave_audit210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from dataclasses import replace
from decimal import Decimal as D

import numpy as np

from band210 import check, committed, finish, options, pins, require
from batch210 import union
from compare190 import LINKS, earlier, root_scan
from nodes41 import decide

SRC = ("wave_audit210.py", "batch210.py", "../hidden_41/nodes41.py", *LINKS, "seeds.json",
       "waves.json", "direct.json", "matches.json", "extra_matches.json", "predictions.json",
       "retry.json", "results.json", "extra_results.json")


def fit(terms, nodes):
    grid = np.linspace(0., 3.75, 2049)
    fit = earlier.old.WaveFit.build((.58, .66), terms, 208, 1.50, nodes, grid)
    return replace(fit, contour=earlier.BoundedContour.build(1.50, nodes))


def selected(seeds, old, terms, nodes, ids):
    instrument = fit(terms, nodes)
    rng = np.random.default_rng(538164)
    result = []
    for j, i in enumerate(rng.permutation(len(seeds))):
        idx = seeds[i]["index"]
        require(old[j]["index"] == idx, "Different order")
        gain = (-1 if rng.integers(2) else 1)*rng.uniform(.5, 2.)
        if idx not in ids:
            rng.integers(0, 256, instrument.grid.nbytes, dtype=np.uint8)
            continue
        samples, diag = instrument.profile(float(seeds[i]["r"]))
        packet, receipt = earlier.previous.borrow(samples*gain, rng)
        require(receipt["before"] == old[j]["receipt"]["before"] == receipt["after"], "Tape drift")
        roots = root_scan(earlier.old.series_task(instrument.grid, packet), count=3,
                          spacing=1/128, start=1/128, stop=12.)
        require(len(roots) == 3, "Incomplete search")
        row = dict(index=idx, first_three=roots, fit=diag, receipt=receipt)
        if (terms, nodes) == (64, 1216):
            require(row == old[j], "Original fit did not replay")
        result.append(row)
    require(len(result) == len(ids), "Panel mismatch")
    return result


def errors(roots, truth):
    return [float(max(abs(D(str(r))-D(z)) for r, z in zip(roots, s["zeros"][:3], strict=True)))
            for s in truth["searches"]]


def run(write):
    committed("waves", "direct", "results", "extra_results", "decisions")
    src = pins(*SRC)
    old = check("waves.json")["forms"]
    seeds = check("seeds.json")["forms"]
    by_cond = sorted(old, key=lambda r: -r["fit"]["condition"])
    worst = max(old, key=lambda r: r["fit"]["heldout"])
    ids = [r["index"] for r in by_cond[:2]]+[worst["index"]]
    require(ids == [17, 18, 23], "Control selection")
    # Compare two single changes on 17, and the truncation change on
    # the second most ill-conditioned fit and largest held-out residual.
    collected = []
    for terms, nodes, subset in [(64, 1216, [17]), (64, 1536, [17]),
                                  (72, 1216, ids), (72, 1536, [17])]:
        rows = selected(seeds, old, terms, nodes, subset)
        collected.append(dict(terms=terms, nodes=nodes, rows=rows))
        print("Wave", terms, nodes, subset, flush=True)
    truth = {v["index"]: v for v in check("direct.json")["forms"]}
    for trial in collected:
        for row in trial["rows"]:
            idx = row["index"]
            row["error"] = errors(row["first_three"], truth[idx])
            print(idx, trial["terms"], trial["nodes"], max(row["error"]), row["fit"]["condition"])
    new = {r["index"]: r["first_three"] for r in collected[2]["rows"]}
    # Counterfactual only. Preserve the full original decision and every failure.
    wave = [new.get(w["index"], w["first_three"]) for w in old]
    checks = {}
    for prefix, read in (("", check), ("extra_", union)):
        predictions = read("predictions.json")["rows"]["fixed"]
        paired = decide(wave, [v["triple"]["roots"] for v in predictions])
        stored = check(prefix+"matches.json")["matches"]["fixed"]
        checks[prefix+"matches"] = dict(unchanged=paired["pairs"] == stored["pairs"], result=paired)
    gaps = [dict(index=r["index"], old=errors(r["first_three"], truth[r["index"]]),
                 revised=errors(z, truth[r["index"]])) for r, z in zip(old, wave, strict=True)]
    print("Counterfactual faults", [r["index"] for r in gaps if max(r["revised"]) >= .001],
          "pairs unchanged", [r["unchanged"] for r in checks.values()])
    finish("wave_audit.json", src, write, controls=ids, trials=collected, gaps=gaps, checks=checks,
           scope="Post-result numerical diagnosis on three selected controls. No change to any registered grade.")


if __name__ == "__main__":
    run(options(__doc__).write)
