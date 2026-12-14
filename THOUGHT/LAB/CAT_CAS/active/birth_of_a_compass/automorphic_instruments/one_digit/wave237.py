"""Check tag collisions in the six reconstructed Picard levels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave237.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 preserve future consistency of anonymous Gaussian prime reports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: memory cost for repeated noisy unordered prime measurements
OFF-FRAME: calibrates frame decisions on a supplied automorphic branch
"""

from itertools import combinations
from flint import arb,ctx
from panel231 import wave
from bound235 import pins
from read235 import SHIFT
from read236 import P
from tag237 import TAG_LIMIT
from peel227 import need,mode,save,encoded

SRC = ("wave237.py","panel231.py","picard230.py","produce230.py","read235.py",
       "read236.py","tag237.py","peel227.py")


def run(write):
    ctx.prec,ctx.threads = 192,1
    levels = wave([(0,arb(0)),(0,2*arb.pi()/arb(2).log())])
    vals = [a-b for pair in levels for a,b in pair]
    need(len(vals)==12,"Levels")
    split = min(abs(x-y) for i,x in enumerate(vals) for j,y in enumerate(vals) if i//2!=j//2)
    same = max(abs(vals[2*i]-vals[2*i+1]) for i in range(6))
    counts = dict(unique=0,multiple=0,cycle=0)
    for idx in combinations(range(12),3):
        tags = [vals[i] for i in idx]
        perm = [p for p in P if all(abs(tags[i]-tags[j]+4*SHIFT)<=TAG_LIMIT
                                     for i,j in enumerate(p))]
        need(P[0] in perm,"True tags rejected")
        counts["unique" if len(perm)==1 else "multiple"] += 1
        counts["cycle"] += int((1,2,0) not in perm)
    rec = dict(inputs=pins(*SRC),counts=counts,gap=split,twin=same,values=vals)
    save("wave237.json",encoded(rec),write)
    print(counts,split,same)


if __name__=="__main__":
    run(mode())
