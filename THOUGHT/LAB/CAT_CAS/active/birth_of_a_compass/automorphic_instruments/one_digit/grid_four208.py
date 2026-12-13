"""Compute the three references for the new targets only after both forecast files are sealed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grid_four208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from band208 import check, finish, options, pins, require
from four208 import SOURCES as FIT
import grids206 as grids
from grid204 import build
from grid208 import SOURCES as GRID

NEW = ("101", "103", "107")
SYSTEM = ((.306, .356), 148, 312, .29, 1.534, 256)
PROJECTIONS = {
    "first": (((.326,), 101, 320, .43, 1.528, 288), ((.320,), 103, 320, .43, 1.528, 288),
              ((.308,), 107, 320, .43, 1.528, 288)),
    "second": (((.331,), 101, 336, .61, 1.534, 272), ((.324,), 103, 336, .61, 1.534, 272),
               ((.312,), 107, 336, .61, 1.534, 272))}
SRC = ("grid_four208.py", *FIT, *GRID, "four.json", "fifth.json", "catalogue.json")


def run(args):
    src = pins(*SRC)
    check("four.json")
    check("fifth.json")
    forms = check("catalogue.json")["forms"]
    m = build(*SYSTEM)
    separate = {k: tuple(build(*r) for r in plans) for k, plans in PROJECTIONS.items()}

    def reference(form):
        projections = {}
        for key, plans in separate.items():
            r = form["r" if key == "first" else "second_r"]
            packet = dict(second=form[key], second_r=r)
            require(len(packet["second"]) == 47, "Fourier budget")
            projections[key] = {p: grids.project(plan, packet, p) for plan, p in zip(plans, NEW, strict=True)}
        return dict(index=form["index"], projections=projections, solve=grids.solve(m, form, "second"))

    out = []
    with patch.object(grids, "PRIMES", NEW), ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(reference, forms if args.write else forms[::-1]):
            out.append(result)
            if len(out)%5 == 0:
                print("New references", len(out), flush=True)
    finish("next.json", src, args.write, system=SYSTEM, projections=PROJECTIONS,
           rows=out if args.write else out[::-1])


if __name__ == "__main__":
    run(options(__doc__))
