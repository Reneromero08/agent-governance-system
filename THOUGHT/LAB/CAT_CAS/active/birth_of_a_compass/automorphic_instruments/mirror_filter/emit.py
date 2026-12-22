"""Visible prime traces using only continued-fraction images of odd determinant.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover a missing Euler factor by discovering a finite dilation restoring reflection
OFF-FRAME: weight two prime level cusp spaces, trivial character, odd good Hecke traces and a bounded dilation alphabet
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path("../trace_return").resolve()))
from common import *
from paths import Space


def good(n,N):
    return n>1 and n%2 and n%N and gcdprime(n)==n


def emit(N):
    space=Space(N)
    d=space.d
    @lru_cache(None)
    def T(p):
        need(good(p,N),"masked determinant")
        return space.op(p)
    for word in [[(3,1)],[(3,1),(5,1)],[(3,1),(5,2),(7,3)],[(3,1),(5,3),(7,7),(11,11)]]:
        H=sum((T(p)*a for p,a in word),Mat(d,d))
        f=H.charpoly()
        if f.gcd(f.derivative()).degree()==0:
            break
    else:
        raise ValueError("no separator")
    powers=[eye(d)]
    for _ in range(2*d-1):
        powers.append(powers[-1]*H)
    V=Mat([m.entries() for m in powers[:d]])
    def integer(x):
        need(x.q==1,"non-integral")
        return int(x)
    def packet(p):
        t=T(p)
        need(t*H==H*t,"commutation")
        return [integer(x) for x in (V*Mat(d*d,1,t.transpose().entries())).entries()]
    return dict(level=N,word=[list(x) for x in word],mom=[integer(trace(m)) for m in powers],
                columns={str(p):packet(p) for p in range(3,972,2) if good(p,N)})


if __name__=="__main__":
    rows=[]
    for n in [151,157,163,167,173,179,181,191]:
        t=emit(n)
        rows.append(t)
        print(n,t["mom"][0],t["word"],flush=True)
    save("signals",rows)
