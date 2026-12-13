"""Apply the previous panel, independent wave and direct integral rules to 206 through 208.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reference206.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from band206 import RULES, LOW, CEILING, check, finish, options, pins
import gas_reference196
import reference198


def sources(*names):
    return pins("reference206.py", *names)


def main(args):
    with patch.multiple(reference198, LOW=LOW, CEILING=CEILING, check=check, finish=finish,
                        pins=sources), patch.object(gas_reference196, "RULES", RULES):
        reference198.main(args)


if __name__ == "__main__":
    main(options(__doc__, ("panel", "wave", "direct")))
