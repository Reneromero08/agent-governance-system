"""Reassign the same lengths independently and compare every paid block boundary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks
"""
from collections import Counter

from landing_source import BLOCK, HOME, PANEL, TIMES, check, read, rows, seal, source_hashes
from reconstruct import trajectory
from stop_policy import DENOM, HORIZONS

LOCK = {
    "MATCH.md": "38b13e673ad7f83a67d8381495e399c42f08f3e26f5cb161ee4cabbc61089906",
    "stopping.json": "e8b69bd79d5ac68df525360d8530cb800978e4f721fd13288411cb230f7bd301",
}


def compare(cases, h, saved):
    n = len(cases)
    lengths = Counter(used[h] for key, values, used in cases)
    count = TIMES[-1]//BLOCK+1
    sums = [sum(values[h][j] for key, values, used in cases) for j in range(count)]
    k = sums.index(max(sums))
    actual = sum(values[h][used[h]] for key, values, used in cases)
    check(saved["totals"]["net"] == actual and saved["horizon"] == h, "Same selected paths")
    check(saved["totals"]["training"] == sum(k*v*BLOCK for k, v in lengths.items()),
          "Mean cost")
    cross = sum(v*sums[i] for i, v in lengths.items())
    conditional, copies = 0, 0
    for key, values, _ in cases:
        for other, _, used in cases:
            if key == other:
                conditional += values[h][used[h]]
                copies += 1
    check(copies == PANEL*n, "Same-clock pairs")
    d = DENOM*n*h
    outcomes = dict(coupled=actual/d, independent=cross/(n*d), same_clock=conditional/(PANEL*d),
                    hindsight=sums[k]/d)
    print("Length control", h, k*BLOCK, outcomes, flush=True)
    return dict(h=h, count=n, paid_per_fixed_step=BLOCK, sums=sums,
                histogram=sorted(lengths.items()), fixed_best=k*BLOCK, actual=actual,
                cross=cross, conditional=conditional, denominator=d, outcomes=outcomes)


def run(write=False):
    check(source_hashes(HOME, LOCK) == LOCK, "Match protocol")
    data = []
    for item in rows("stops.jsonl"):
        if item["panel"] >= PANEL:
            data.append(trajectory(item))
    check(len(data) == PANEL*44, "Fresh paths")
    saved = read("stopping.json")["fresh"]
    rows_out = [compare(data, h, s) for h, s in zip(HORIZONS, saved, strict=True)]
    out = dict(hashes=source_hashes(HOME, [*LOCK, "reconstruct.py", "timing.py"]), cases=rows_out)
    seal("timing.json", out, write)
    return out
