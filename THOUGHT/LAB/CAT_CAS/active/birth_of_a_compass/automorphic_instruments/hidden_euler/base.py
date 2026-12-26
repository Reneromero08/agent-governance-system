"""Shared reader conventions, with no lattice inventory.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the multiplicative waves and predict prime actions from anonymous spatial correspondences
OFF-FRAME: full inverse-paired quadratic lattice bank, index-prime actions and an odd finite abelian model
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,load,save,need
from math import isqrt,gcd
from collections import Counter,deque
from functools import lru_cache
from flint import arb as R,acb as C,ctx
ctx.prec=176
ctx.threads=1


def prime(n):
    return n>1 and all(n%p for p in range(2,isqrt(n)+1))


N=4096
P=[n for n in range(2,N+1) if prime(n)]
BANK=[p for p in P if p<=97]
TEST=[p for p in P if 97<p<=131]
NEW=[p for p in range(N+1,N+500) if prime(p)][:16]
