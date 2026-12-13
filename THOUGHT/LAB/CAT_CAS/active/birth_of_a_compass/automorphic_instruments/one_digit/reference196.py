"""Translate the full search and reuse the two independent wave computations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reference196.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from band196 import LOW, CEILING, check, finish, options, pins
import catalogue194
import compare190


def main(args):
    route = dict(pins=pins,check=check,finish=finish)
    if args.stage == "panel":
        with patch.multiple(catalogue194,LOW=LOW,CEILING=CEILING,OFFSET=LOW-178,
                            LINKS=("reference196.py",*catalogue194.LINKS),**route):
            catalogue194.run(args)
        return
    with patch.multiple(compare190,LINKS=("reference196.py",*compare190.LINKS),**route), \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "wave":
            compare190.wave(pool,args.write)
        else:
            compare190.direct(pool,args.gp,args.write)


if __name__ == "__main__":
    main(options(__doc__, ("panel","wave","direct")))
