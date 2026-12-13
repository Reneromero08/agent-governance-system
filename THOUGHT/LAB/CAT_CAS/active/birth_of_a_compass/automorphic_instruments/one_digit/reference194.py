"""Keep the wave mesh and the two PARI quadratures independent of forecasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reference194.py wave --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from band194 import check, finish, options, pins
import compare190


def run(args):
    # Only path routing and hashes change. The wave stage consumes six-place
    # spectral seeds. GP sees the second grid through term 47. Neither reads
    # a prime forecast, match, or the output of the other integrator.
    links = ("reference194.py", *compare190.LINKS)
    with patch.multiple(compare190, pins=pins, check=check, finish=finish, LINKS=links), \
            ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.stage == "wave":
            compare190.wave(pool, args.write)
        else:
            compare190.direct(pool, args.gp, args.write)


if __name__ == "__main__":
    run(options(__doc__, ("wave", "direct")))
