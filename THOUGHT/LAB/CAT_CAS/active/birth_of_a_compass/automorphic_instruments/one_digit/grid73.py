"""Evaluate 73 and 79 by two independent sine grids and individual projections.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grid73.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from band206 import check, finish, options, pins
import grids206 as g
from grid204 import build, SIDES
from predict73 import SRC

SOLVES = (((.420, .470), 112, 260, .29, 1.534, 256),
          ((.427, .457), 108, 252, .77, 1.539, 272))
PROJECT = {str(p): ((h,), p, *g.DIRECT[2:]) for p, h in ((73, .451), (79, .417))}
SOURCES = ("grid73.py", *SRC, *g.SRC, "extension.json")


def run(args):
    src = pins(*SOURCES)
    check("extension.json")
    forms = check("catalogue.json")["forms"]
    systems = [build(*rule) for rule in SOLVES]
    direct = {p: build(*rule) for p, rule in PROJECT.items()}

    def task(f):
        solves = {k: g.solve(grid, f, k) for k, grid in zip(SIDES, systems, strict=True)}
        extra = {p: g.project(grid, f, p) for p, grid in direct.items()}
        return dict(index=f["index"], **solves, project=extra)

    with patch.object(g, "PRIMES", tuple(PROJECT)), ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(task, forms if args.write else forms[::-1]):
            rows.append(row)
            if len(rows)%4 == 0:
                print("Extended grids", len(rows), flush=True)
    finish("lower.json", src, args.write, solves=SOLVES, projection=PROJECT,
           rows=rows if args.write else rows[::-1])


if __name__ == "__main__":
    run(options(__doc__))
