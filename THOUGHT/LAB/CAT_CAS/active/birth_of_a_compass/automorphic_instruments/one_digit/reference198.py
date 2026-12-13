"""Translate the panel, split observations and make the two independent wave references.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reference198.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

from band198 import LOW, CEILING, P, check, finish, options, pins, require
import catalogue194
import compare190
import gas_reference196

LINK = "reference198.py"


def split(write):
    src = pins(LINK, "public.json")
    bank = check("public.json")
    require(tuple(bank["primes"]) == P, "Unexpected packet order")
    packets = [x[:11] for x in bank["packets"]]
    require(len(set(map(tuple, packets))) == len(packets), "Repeated prefix")
    order = np.random.default_rng(538198).permutation(len(packets))
    finish("eleven.json", src, write, primes=P[:11], packets=[packets[j] for j in order])


def direct(name, src, write, **values):
    require(name == "gas_direct.json", "Unexpected reference output")
    finish("direct.json", src, write, last_term=47, **values)


def main(args):
    route = dict(pins=pins, check=check, finish=finish)
    if args.stage == "panel":
        with patch.multiple(catalogue194, LOW=LOW, CEILING=CEILING, OFFSET=LOW-178,
                            LINKS=(LINK, *catalogue194.LINKS), **route):
            catalogue194.run(args)
        split(args.write)
    elif args.stage == "wave":
        check("predictions.json")
        with patch.multiple(compare190, LINKS=(LINK, *compare190.LINKS), **route), \
                ThreadPoolExecutor(max_workers=args.workers) as pool:
            compare190.wave(pool, args.write)
    else:
        check("fourths.json")
        require(all(len(f["second"]) == 47 for f in check("catalogue.json")["forms"]),
                "Unexpected truncation")
        with patch.multiple(gas_reference196, pins=pins, check=check, finish=direct,
                            LINKS=(LINK, *gas_reference196.LINKS)):
            gas_reference196.run(args)


if __name__ == "__main__":
    main(options(__doc__, ("panel", "wave", "direct")))
