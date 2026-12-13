"""Route the four sealed reply filenames through the same band prefix as the writer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reply220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from unittest.mock import patch

from ask220 import ARMS
from band220 import frozen, options, path, require
import decide220
import radius220


def run(args):
    require(1<=args.workers<=4,"Worker limit")
    for mod,call,prefix in ((decide220,decide220.run,"reply_"),(radius220,radius220.respond,"stress_reply_")):
        def read(name):
            require(name in {prefix+a+".json" for a in ARMS}, "Unexpected input")
            return frozen(path(name))
        with patch.object(mod,"frozen",read),patch.object(mod,"SRC",(*mod.SRC,"reply220.py")):
            call(args)


if __name__=="__main__":
    run(options(__doc__))
