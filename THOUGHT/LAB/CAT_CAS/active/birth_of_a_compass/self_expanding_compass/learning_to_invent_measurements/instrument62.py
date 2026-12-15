"""A complex reference, a priced collective probe and a phase decoder.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from hashlib import sha256
import cmath
import math
from survey62 import collect
from decode62 import solve


def digest(mask):
    return sha256(mask.to_bytes((mask.bit_length()+7)//8,"little")).hexdigest()


def sensor(n,b,changes,seed,erase):
    # The harness knows the sparse list for efficient simulation. The
    # bill counts every addressed site, including every silent one.
    mod = 1<<b
    base = cmath.rect(1.0,math.tau*((seed*5917+227)%100003)/100003)
    phase = [(1<<(j-1),cmath.rect(1.0,math.tau*z/mod)) for j,z in changes.items()]
    tape = []
    def observe(mask):
        if type(mask)!=int or mask<0 or mask.bit_length()>n or bool(mask)!=bool(tape):
            raise ValueError("bad access")
        tag = digest(mask)
        blind = erase and mask and sha256((str(seed)+tag).encode()).digest()[0]<64
        v = None
        if not blind:
            v = base
            for bit,unit in phase:
                if mask&bit:
                    v *= unit
        tape.append((tag,mask.bit_count(),v is None))
        return v
    return observe,tape


def read(plan,m,k,b,observe,cap,seed,mode="replace",reverse=False):
    if plan is None:
        return None,dict(unsupported=1)
    mod = 1<<b
    base = observe(0)
    def ask(mask):
        x = observe(mask)
        if x is None:
            return None
        u = x*base.conjugate()
        angle = cmath.phase(u)*mod/math.tau
        j = round(angle)
        if abs(angle-j)>1e-7:
            raise ValueError("outside calibration")
        return (-j if reverse else j)%mod
    bundle,info = collect(plan,ask,cap-1,seed,mode)
    cost = Counter(info)
    cost.update(paid=1,anchor=1)
    result = solve(plan,m,k,b,bundle,cost)
    return result,dict(cost)
