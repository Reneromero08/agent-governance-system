"""Only observation units and file gates.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer hidden dimension, reflection and product laws from anonymous trace waves
OFF-FRAME: prime level newspace, small integer weight, real self-adjoint actions, full trace and bounded Fourier tail
"""
from pathlib import Path
import sys,json
from flint import fmpq_mat as Mat,fmpq as Q,arb,arb_mat,ctx
from itertools import combinations,combinations_with_replacement
from functools import lru_cache
from math import isqrt
ctx.prec=240
ctx.threads=1
U=list(range(1,18))
P=[19,23,29,31]
Z=10**12
def need(flag,msg):
    if not flag:
        raise ValueError(msg)
def load(name):
    return json.loads(Path(name+".json").read_text())
def save(name,x):
    if "--check" in sys.argv:
        need(load(name)==x,name+" drift")
    else:
        with open(name+".json","x") as f:
            f.write(json.dumps(x,separators=(",",":"))+"\n")
def guard(names,out):
    allowed=[s+".json" for s in names]+([out+".json"] if "--check" in sys.argv else [])
    def hook(event,args):
        if event=="open" and args[0] not in allowed:
            if args[0]!=out+".json" or args[1]!="x":
                raise PermissionError(str(args[0]))
    sys.addaudithook(hook)
    try:
        load("key")
    except PermissionError:
        return
    raise ValueError("answer access")
def trace(M):
    return sum(M[i,i] for i in range(M.nrows()))
def eye(d):
    return Mat([[int(i==j) for j in range(d)] for i in range(d)])
def gcdprime(n):
    return next((p for p in range(2,isqrt(n)+1) if n%p==0),n)
def quant(x):
    return int((x*Z+arb(1)/2).floor().unique_fmpz())
