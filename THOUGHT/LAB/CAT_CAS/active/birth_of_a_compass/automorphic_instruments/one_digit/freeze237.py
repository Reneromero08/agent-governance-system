"""Pin formulae and protocols before generating further measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh freeze237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from bound235 import pins
from peel227 import digest,encoded,lock,save,mode

INPUTS = ("MEMORY_PLAN237.md","freeze237.py","rank237.py","stream237.py","read237.py",
          "bound236.json","panel236.json","bound235.json","common236.py","read236.py",
          "read235.py","panel235.py","panel234.py","panel233.py","bound235.py",
          "panel231.py","peel227.py","blind233.py","instrument233.json","lattice229.py",
          "panel235.json","blind235.json","grade235.py","correlate233.json","repeat236.json")


def run(write):
    src = pins(*INPUTS)
    for p,s in src.items():
        if "237" not in p:
            assert digest(lock(p))==s
    raw = encoded(dict(inputs=src))
    save("register237.json",raw,write)
    print(digest(raw))


if __name__=="__main__":
    run(mode())
