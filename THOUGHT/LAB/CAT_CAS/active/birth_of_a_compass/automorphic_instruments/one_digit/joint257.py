"""Decode the complete split-prime disk from a noisy packet and a fixed-length message of means.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import prod
from pathlib import Path

import numpy as np
from scipy.linalg import cho_solve
from atlas256 import split,EPS
from bridge256 import coefficients,generate
from frame257 import angle,SITES,RHO
from instrument257 import build,NS,signed,PAIRS
from residual257 import HARD
from limits257 import BASE,BUDGET
from grade254 import load,check
from peel227 import save,mode,lock,need,encoded,digest

DIRECTIONS = split()
OUTER = sorted(p for p in DIRECTIONS if 5*p>4624)


def send(pairs,sizes):
    # The encoder sees the true means only. No access to the noise.
    code = 0
    for p,k in sizes.items():
        x,y = pairs[p]
        m = (x+y)/2
        need(-2<=m<=2,"Outside mean domain")
        digit = min(k-1,int((m+2)*k/4))
        code = code*k+digit
    return code


def receive(code,sizes,differences):
    pairs = {}
    for p,k in reversed(sizes.items()):
        code,j = divmod(code,k)
        m = -2+F(4*j+2,k)
        d = differences[p]/2
        pairs[p] = (m+d,m-d)
    need(code==0,"Code range")
    return pairs


def schedule(outer,b):
    sizes = {p:outer["rows"][str(p)]["sizes"][str(b)] for p in OUTER}
    cap = {p:BASE*F(outer["rows"][str(p)]["multiplier"])/2**b for p in OUTER}
    worst = max(2/F(sizes[p])+cap[p]/2 for p in OUTER)
    bits = (prod(sizes.values())-1).bit_length()
    need(worst<=EPS and bits==outer["table"][str(b)]["bits"],"Noisy mean budget")
    # Test both endpoints of each cell at both extremal signed errors.
    for p,k in sizes.items():
        for j in range(k):
            for m in (-2+F(4*j,k),-2+F(4*j+4,k)):
                for err in (cap[p],-cap[p]):
                    v = receive(j,{p:k},{p:err})[p]
                    need(max(abs(x-m) for x in v)<=EPS,"Cell endpoint")
    return sizes,dict(bits=bits,worst=str(worst),message_count=str(prod(sizes.values())),
                      tests=4*sum(sizes.values()),readings=SITES,extra_bits=SITES*b)


def solve(bank,packet,adjust,rounds=36):
    A,B,w,L,bounds = bank
    def residual(x):
        u,v = A@x,B@x
        delta = packet-.5*np.log1p(2*u+u*u+v*v)
        return (delta-w@delta)*w[:,None]
    x = np.zeros((A.shape[1],packet.shape[1]))
    for _ in range(rounds):
        correction = cho_solve(L,A.T@residual(x))*float(1-RHO**2)
        x = np.clip(x+correction,-bounds[:,None],bounds[:,None])
    ids = [NS.index(p*5) for p in HARD]+[NS.index(p) for p in adjust]
    x[ids] += 2*A[:,ids].T@residual(x)
    z = {n:u*(n/5)**3.5 for n,u in zip(NS,x,strict=True)}
    c,s = map(float,angle((2,1),64))
    S = np.clip(z[25]/(2*c),-4,4)
    X = np.sqrt(np.clip((2*z[125]-2*(3-8*c*c)-(6*c*c-1)*S*S)/(2*c*c-1),.04,16))
    inside = {p:signed(p,z) for p in PAIRS}
    inside[5] = np.array([(S+X)/2,(S-X)/2])
    contrasts = {p:z[p]*X*s/float(angle(DIRECTIONS[p],64)[1]) for p in OUTER}
    return inside,contrasts


def cases():
    w = generate(257001,F(0))
    u = generate(257002,F(0))
    u[2,1],u[2,-1] = F(1,10),F(-1,10)
    out = [w,u]
    x,y = DIRECTIONS[3701]
    for d in (F(30001,2000000),F(-30001,2000000)):
        v = dict.fromkeys(w,F(0))
        v[2,1],v[2,-1],v[x,y],v[x,-y] = F(2),F(-2),d,-d
        out.append(v)
    return out


def demo(outer):
    bank = build()
    A,B = bank[:2]
    worlds = cases()
    column,truth = [],[]
    for v in worlds:
        wave = coefficients(v)
        column.append([float(wave[n]/wave[5])*(5/n)**3.5 for n in NS])
        truth.append({p:(v[x,y],v[x,-y]) for p,(x,y) in DIRECTIONS.items()})
    u,v = A@np.array(column).T,B@np.array(column).T
    raw = .5*np.log1p(2*u+u*u+v*v)
    incl = [p for p in OUTER if (a:=outer["rows"][str(p)]["correction"])
            and F(a["error"])<BUDGET]
    sign = np.sign(A[:,NS.index(3701)])
    gain = np.array([.01,-.02,-.05,.04])
    reports = {}
    for depth in (31,33):
        sizes,row = schedule(outer,depth)
        code = [send(r,sizes) for r in truth]
        need(all(c<2**row["bits"] for c in code),"Code overflow")
        eps = float(BASE/2**depth)
        mask = np.column_stack((sign,-sign,sign,-sign))
        sample = raw+gain+.90*eps*mask
        need(np.max(abs(sample-raw-gain))<=eps,"Numerical noise")
        before = digest(sample.tobytes())
        inner,con = solve(bank,sample,incl)
        need(digest(sample.tobytes())==before,"Tape mutation")
        observations = []
        for i,values in enumerate(truth):
            differences = {p:F(float(x[i])) for p,x in con.items()}
            both = {**receive(code[i],sizes,differences),
                    **{p:tuple(map(F,map(float,x[:,i]))) for p,x in inner.items()}}
            errors = {p:max(abs(x-y) for x,y in zip(values[p],both[p],strict=True))
                      for p in values}
            miss = max(abs(differences[p]-values[p][0]+values[p][1]) for p in OUTER)
            need(max(errors.values())<=EPS and miss<=EPS and len(errors)==307,"Finite demo")
            observations.append(dict(pairs=len(errors),worst=str(max(errors.values())),
                                  hardest=max(errors,key=errors.get),difference=str(miss),
                                  word=digest(encoded(str(code[i])))))
        print(depth,row["bits"],[float(F(v["worst"])) for v in observations],flush=True)
        reports[depth] = dict(**row,observations=observations,samples=before)
    return dict(trials=reports,corrected=incl,rounds=36)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in ("outer257.py","outer257.json","instrument257.py",
          "residual257.py","frame257.py","limits257.py","bridge256.py","atlas256.py")}
    src["joint257.py"] = digest(Path(__file__).read_bytes())
    record = load("outer257.json")
    check(record["inputs"])
    save("joint257.json",encoded(dict(inputs=src,**demo(record))),write)
