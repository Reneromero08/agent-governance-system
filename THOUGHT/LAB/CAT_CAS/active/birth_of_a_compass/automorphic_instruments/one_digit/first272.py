"""Restore full radius 23 on the four already solved calibration levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only
"""
from levels240 import solve
from sample242 import seeds
from grade254 import load
from peel227 import encoded, mode, need, save


def run():
    rows = []
    for i, (s, old) in enumerate(zip(seeds()[:4], load("trial270.json")["rows"], strict=True)):
        w, err = solve(s, 23, 56, 288)
        need(s == old["seed"] and max(err) < 1e-8, "Archive identity or fit")
        c = [format(v, ".18f") for v in w.coef]
        subset = [v for v, a, b in zip(c, w.u, w.v, strict=True) if a*a+b*b <= 18**2]
        need(subset == old["coefficients"], "Different radius-18 input")
        rows.append(dict(id=i, seed=s, coefficients=c))
        print(i, s, len(c), flush=True)
    return dict(radius=23, rows=rows)


if __name__ == "__main__":
    save("first272.json", encoded(run()), mode())
