"""Register the pilot design and pre-query rules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh freeze238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from pilot238 import INPUTS
from bound235 import pins
from peel227 import digest,encoded,lock,save,mode,need


def run(write):
    src = pins(*INPUTS)
    for f in INPUTS:
        if "238" not in f:
            need(src[f]==digest(lock(f)),"Source drift")
    raw = encoded(dict(inputs=src))
    save("register238.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())
