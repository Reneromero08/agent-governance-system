"""Certify the two-reading law and test every small independent support and disclosure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh paired220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from collections import Counter
from functools import lru_cache, reduce
from itertools import product
from operator import and_
import subprocess

from band220 import finish, options, pins, require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary

LAWS = ("includePair","interchange","risks","tied")
SRC = ("paired220.py","TwoReadings.lean","IntervalQueries.lean","Disclosures.lean","order212.py",
       "theory194.py","verify188.py","QUESTIONS218.md","TRANSFER220.md")


def finite():
    # Bit 0 is -1/2, bit 1 is +1/2. These points detect all nonempty
    # intersections of (-1,0), (0,1) and (-1,1), encoded as 1,2,3.
    sets = [tuple(j for j in range(1,4) if m&(1<<(j-1))) for m in range(1,8)]
    states = [(s,(i,j)) for s in sets for i,j in product(s,repeat=2)]
    @lru_cache(None)
    def certain(groups):
        # Each pair contributes the intersection of two independently
        # chosen allowed readings. Test every combination of the pairs.
        pairs = [sorted({x & y for x,y in product(g,repeat=2)}) for g in groups]
        return all(reduce(and_,w) for w in product(*pairs))
    counts = Counter()
    for example in product(states,repeat=3):
        domain,realized = zip(*example,strict=True)
        hidden = list(map(lambda g:reduce(and_,g),domain))
        obs = [i&j for i,j in realized]
        legal = reduce(and_,obs)
        risks = [sum(1<<k for k,a in enumerate(hidden) if not a&bit)
                 for bit in (1,2) if legal&bit]
        counts["inventories"] += 1
        for mask in range(8):
            # For a fixed pair take its intersection, then treat that
            # result as the single effective restriction at this site.
            worlds = tuple((obs[j],) if mask&(1<<j) else domain[j] for j in range(3))
            always = certain(worlds)
            common = reduce(and_,[reduce(and_,w) for w in worlds])
            sufficient = any(mask&r==r for r in risks)
            require(always==bool(common)==sufficient,"Finite contradiction")
            counts["questions"] += 1
            counts["yes"] += int(always)
    return dict(counts)


def run(write):
    src = pins(*SRC)
    before = engine()
    version = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in version,"Lean version")
    laws = {"TwoReadings":proof("TwoReadings",LAWS),
            "IntervalQueries":proof("IntervalQueries",("maximum","obstruction","twoSuffice","allNeeded")),
            "Disclosures":proof("Disclosures",("hitting","forced","exactSet"))}
    counts = finite()
    require(before==engine(),"FormalGen drift")
    print(version,counts,flush=True)
    finish("paired.json",src,write,version=version,engine=before,laws=laws,finite=counts,
           scope="The two-obstruction premise is explicit. Tying the two replies can break interchange. "
                 "Finite enumeration is a separate check on three intervals and three sites.")


if __name__=="__main__":
    run(options(__doc__).write)
