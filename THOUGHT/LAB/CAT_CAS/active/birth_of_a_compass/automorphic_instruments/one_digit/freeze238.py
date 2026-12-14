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
from bound235 import load

REG = "fbdd3eea02ddca011bcdcab53ba9dbc898db822b1b779932f8696fdb303b3cd6"
REPAIRED = ("pilot238.py","predict238.py","freeze238.py")


def run(write):
    src = pins(*INPUTS)
    for f in INPUTS:
        if "238" not in f:
            need(src[f]==digest(lock(f)),"Source drift")
    need(digest(lock("register238.json"))==REG,"Original seed")
    old = load("register238.json")["inputs"]
    fix = pins(*REPAIRED)
    need(dict(old,**fix)==src,"Changed unamended input")
    note = ("Before third observations, the nominal box containment assertion failed. "
            "A nested pair of widths 2 and 6 can have signed gap -4. "
            "The width pruning shortcut was invalid. Use the registered min-max "
            "over all rival pairs, dropping only contained boxes within one label. "
            "Reuse exactly the original seed, cohorts, instruments and estimands.")
    raw = encoded(dict(inputs=pins("register238.json",*INPUTS),replacements=fix,correction=note))
    save("repair238.json",raw,write)
    print(REG,digest(raw))


if __name__=="__main__":
    run(mode())
