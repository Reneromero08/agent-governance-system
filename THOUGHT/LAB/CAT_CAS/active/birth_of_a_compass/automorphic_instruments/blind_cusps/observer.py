"""Anonymous two-stage observer. No family catalogue or special functions.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind transfer to holomorphic cusp forms
OFF-FRAME: theory with supplied leading cusp model, normalization and two candidate transports
"""
from decimal import Decimal as D, getcontext
import sys

getcontext().prec = 60
T = 10**14


def guard(event,args):
    if event in ("open","os.system","subprocess.Popen","socket.connect","import"):
        raise PermissionError(event)


def read(n):
    v = [int(a) for a in input().split()]
    if len(v)!=n:
        raise ValueError("wire length")
    return v


def fit(x,values):
    # log amplitude = constant + b log(x) - slope*x, at x,2x,4x
    a,b,c = [D(v)/T for v in values]
    drop = 2*b-a-c
    power = (b-a+drop)/D(2).ln()
    return drop/x,power


def snap(v):
    n = round(v)
    if abs(v-n)>D("1e-8"):
        raise ValueError("no integer")
    return n


def infer():
    sys.addaudithook(guard)
    x,*v = read(7)
    high,h = fit(x,v[:3])
    low,l = fit(x,v[3:])
    N,k = snap(high/low),snap(l-h)
    if snap(h)!=0 or low<=0 or k<=0 or N<=0:
        raise ValueError("outside model")
    # The leading coefficient at infinity is already fixed. Among
    # reciprocal sites prefer the brightest with >= 100 decay lengths.
    eligible = [j for j in range(3) if low*x*2**j>=100]
    site = max(eligible,key=lambda j:v[j+3])+3
    print(N,k,site,flush=True)
    a,b = read(2)
    if abs(a*a+b*b-T*T)>8*T:
        raise ValueError("nonunit")
    # A direct return multiplies by the phase twice. A conjugate
    # return instead multiplies by the squared modulus.
    direct = abs(a*a-b*b-T*T)<=8*T and abs(2*a*b)<=8*T
    print(a,b,int(direct),flush=True)


if __name__=="__main__":
    infer()
