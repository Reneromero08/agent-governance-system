"""Observer-neutral conventions.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: discover global lattice ambiguity hidden by every local quadratic measurement
OFF-FRAME: binary integral positive forms, unlabelled congruence counts, one minimum and binary spatial cutoffs
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import guard,load,save,need
from math import gcd,isqrt
from collections import Counter
from flint import acb as C, arb as R,ctx
ctx.prec=208
ctx.threads=1


def prime(p):
    return p>=2 and all(p%i for i in range(2,isqrt(p)+1))


probes=[x for x in range(3,132,2) if prime(x)]
held=[x for x in range(137,252,2) if prime(x)]
shells=[x for x in range(2,4097) if prime(x)]
