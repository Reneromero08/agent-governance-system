"""Build key and mask expressions by refuting them on self-generated response equations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from collections import Counter
from itertools import combinations,product
from math import comb,perm
from pathlib import Path
from random import Random
import sys

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent/"pricing_a_measurement"
sys.path.insert(0,str(PRIOR))
from search import (check,combine,dual,parity,forecast,represent,
                    tabulate,translated,by_weight,Recipe,Family)
from diagnose import random_case

LIMIT = 65536
SLOTS = 4096


def apply(code,x,y,width):
    # A four-bit truth table, index 2*x + y, lifted bitwise.
    z = 0
    if code&1:
        z |= ~(x|y)
    if code&2:
        z |= ~x&y
    if code&4:
        z |= x&~y
    if code&8:
        z |= x&y
    return z&((1<<width)-1)


def synthesize(recipe,seed):
    # Each proposed program maps a desired response and one fragment
    # to a key, then maps a retrieved mask and that fragment to a mask.
    # There is no prescribed operator for either step.
    A = recipe.responses
    m = len(A)
    width = max(a.bit_length() for a in A)
    rng = Random(seed)
    live = list(product(range(16),repeat=2))
    history = []
    attempts = 0
    for j in range(512):
        a,b = rng.getrandbits(m),rng.getrandbits(m)
        v = rng.getrandbits(m)
        if j%3==1:
            # Split an arbitrary known whole at a random support cut.
            a,b = v&a,v&~a
        elif j%3==2:
            # Extra experiments in which both fragments must overlap.
            a,b = v,v
            v = 0
        t,x,y = (combine(A,z) for z in (v,a,b))
        survivors = []
        for key,join in live:
            attempts += 1
            predicted = apply(key,t,y,width)
            result = apply(join,a,b,m)
            actual = combine(A,result)
            # The equation must hold in both directions for the
            # hypothesized operator and preserve the requested cost bound.
            if ((x==predicted)==(actual==t) and result.bit_count()<=a.bit_count()+b.bit_count()
                    and (j%3!=1 or actual==t)):
                survivors.append((key,join))
        if len(survivors)<len(live):
            history.append(dict(step=j,whole=v,left=a,right=b,before=len(live),live=survivors))
        live = survivors
        if len(live)<=1:
            break
    return dict(history=history,tests=attempts,observations=j+1,live=live)


def independent_law(code):
    key,join = code
    # Verify scalar operation including cancellation and identities.
    # Exhaust all four-column binary maps, without the learner's evaluator.
    def scalar(f,a,b):
        return (f>>(2*a+b))&1
    def word(f,a,b):
        return sum(scalar(f,(a>>k)&1,(b>>k)&1)<<k for k in range(4))
    for a,b,t in product(range(2),repeat=3):
        if (a==scalar(key,t,b))!=(a^b==t) or scalar(join,a,b)!=a^b:
            return False
    for a,b in product(range(16),repeat=2):
        z = word(join,a,b)
        if z!=apply(join,a,b,4) or z.bit_count()>a.bit_count()+b.bit_count():
            return False
        for row in range(16):
            for t in (0,1):
                if (parity(a,row)==scalar(key,t,parity(b,row)))!=(parity(z,row)==t):
                    return False
    return True


def shells(m,k):
    return combinations(range(m),k)


def cost(op,m,k):
    return (comb,perm,lambda n,j:n**j,lambda n,j:2**j,
            lambda n,j:n*j,lambda n,j:n+j)[op](m,k)


def coverage(op,a,b):
    return (a,b,a+b,max(a,b),min(a,b),a*b,abs(a-b),a^b,2*a,2*b)[op]


def model(code):
    _,join = code
    sizes = list(range(6))
    radii = list(range(10))
    history = []
    counts = Counter()
    for n in range(1,8):
        for k in range(1,n+1):
            count = sum(1 for _ in shells(n,k))
            sizes = [j for j in sizes if cost(j,n,k)==count]
            counts["shells"] += count
    for a,b in product(range(4),repeat=2):
        n = 7
        candidates = {apply(join,x,y,n) for x in range(1<<n) if x.bit_count()<=a
                      for y in range(1<<n) if y.bit_count()<=b}
        depth = min(z.bit_count() for z in range(1<<n) if z not in candidates)-1
        counts["compositions"] += sum(comb(n,k) for k in range(a+1))*sum(
            comb(n,k) for k in range(b+1))
        radii = [p for p in radii if coverage(p,a,b)==depth]
        history.append([a,b,depth,radii])
    check(len(sizes)==len(radii)==1,"Ambiguous prefix costs")
    return dict(history=history,charges=dict(counts),live=sizes+radii)


def programs(problem,program,period):
    recipe = represent(problem,program,period)
    result = synthesize(recipe,3025563)
    check(len(result["live"])==1,"Cannot justify a unique expression")
    code = list(result["live"][0])
    check(independent_law(code),"Failed compositional identity")
    learned = model(code)
    return code+learned["live"],result,learned
