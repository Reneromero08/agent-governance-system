"""Compute the registered lower grids and separate projections up to mode 97.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grid208.py high --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from band208 import check, finish, options, pins
import grids206 as g
import grid73
from grid204 import SIDES, build
from predict208 import SRC

TOP = ("53", "59", "61", "67", "71", "73", "79")
HIGH = ("83", "89", "97")
HEIGHTS = (.492, .464, .451, .417, .400, .373, .342)
PROJECT = {p: ((h,), int(p), *g.DIRECT[2:]) for p, h in zip(TOP[3:]+HIGH, HEIGHTS, strict=True)}
LOWER = (((.340, .390), 136, 296, .29, 1.534, 256),
         ((.346, .396), 132, 288, .77, 1.539, 272))
CONFIG = {"base": (grid73.SOLVES, TOP), "high": (LOWER, HIGH)}
SOURCES = ("grid208.py", *grid73.SOURCES, *SRC)


def run(args):
    src = pins(*SOURCES)
    check("extension.json")
    forms = check("catalogue.json")["forms"]
    rules, primes = CONFIG[args.stage]
    systems = [build(*rule) for rule in rules]
    plans = {p: PROJECT[p] for p in primes if p in PROJECT}
    direct = {p: build(*rule) for p, rule in plans.items()}

    def task(f):
        solves = {k: g.solve(grid, f, k) for k, grid in zip(SIDES, systems, strict=True)}
        extra = {p: g.project(grid, f, p) for p, grid in direct.items()}
        return dict(index=f["index"], **solves, project=extra)

    with patch.object(g, "PRIMES", primes), ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(task, forms if args.write else forms[::-1]):
            rows.append(row)
            if len(rows)%5 == 0:
                print("Grid", args.stage, len(rows), flush=True)
    finish(args.stage+".json", src, args.write, solves=rules, projection=plans,
           rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    run(options(__doc__, tuple(CONFIG)))
