"""Certify a four-pair recovery filter and separate odd filters for sign transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh instrument233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from flint import arb,acb,ctx
import numpy as np

from search232 import solve,SCALE
from bound232 import upper,split
from height231 import above,U
from peel227 import HERE,digest,encoded,mode,need,save

ALICE = (17,49,60,99)
TARGET = ((2,1),(3,2),(4,1),(5,2))
T = (50,1000)
BAND = 158
H = 96
SRC = ("instrument233.py","search232.py","bound232.py","height231.py","budget229.py","peel227.py")


def alice():
    # Chosen on the model, prior to generating any readings.
    ticks = [75082604902743,32825814286087,341294870896774,-470667305037650,
             -44571572362186,-65536676763218,-341294870896774,472867134974224]
    d = dict(height=50000,cap=max(ALICE),pair=[-60,17],
             row=list(zip((*ALICE,*[-m for m in ALICE]),ticks,strict=True)))
    bounds = upper(d)
    need(bounds["readings"]==8,"Wrong layout")
    return dict(design=d,bounds=bounds)


def find(t,pair):
    # The linear program only proposes a filter. All subsequent bounds
    # use the actual rounded coefficients, including their bias.
    p = np.array([complex(*v) for v in split(12)])
    j = split(12).index(pair)
    m = np.array([i for i in range(1,BAND+1) if i not in ALICE])
    M = np.outer(4*m,np.angle(p))
    r = abs(p)**-6
    delta = np.log(abs(p))*t/1000
    C = np.column_stack([4/k*np.sin(k*M)*(r**k*np.sin(k*delta)) for k in range(1,6)])
    A = np.column_stack([C[:,j]/4,np.delete(C,j,axis=1)])
    A = A[:,np.max(abs(A),axis=0)>1e-12]
    _,q = solve(A*99999,[(None,None)]+[(-1.,1.)]*(A.shape[1]-1))
    row = [(int(i),round(float(w)*SCALE)) for i,w in zip(m,q,strict=True) if w]
    return [(i,w) for i,w in row if w]


def budget(t,pair,row):
    sites = dict(row)
    need(len(sites)==len(row)>0 and all(1<=i<=BAND and i not in ALICE
         and type(w) is int and w for i,w in row),"Bob layout")
    q = {i:arb(w)/SCALE for i,w in row}
    norm = sum(map(abs,q.values()))
    noise = norm/99999
    leak = higher = tail = arb(0)
    need(tuple(pair) in split(H),"Missing target")
    for a,b in split(H):
        z = acb(a,b)
        angle = z.arg()
        r = abs(z)**-6
        delta = abs(z).log()*t/1000
        K = 5 if a<=8 else 1
        for k in range(1,K+1):
            proj = sum(w*(4*i*k*angle).sin() for i,w in q.items())
            gain = r**k*(k*delta).sin()*proj
            if k==1:
                leak += 4*abs(gain-int((a,b)==tuple(pair)))
            else:
                higher += 4*abs(gain)/k
        tail += 4*r**(K+1)/((K+1)*(1-r))
    beyond = 1/(arb(H)**4*(1-arb(H+1)**-6))
    costs = list(map(above,[noise,leak,higher,norm*tail,norm*beyond]))
    pressure = above(norm*(arb(95)/10**7).atanh())
    return dict(norm=above(norm),costs=costs,radius=sum(costs),pressure=pressure)


def wall(t,pair):
    # Angular-independent obstruction on the signed difference. All other
    # weights, even those of an orientation standard, can be kept fixed.
    w = arb(30001)/10**6
    p = abs(acb(*pair))
    r = p**-6
    d = p.log()*t/1000
    half = 2*w*r*d+4*r**3/(3*(1-r*r))
    return above(half.exp()-1)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest((HERE/f).read_bytes()) for f in SRC}
    dst = "instrument233.json"
    saved = None if write else json.loads((HERE/dst).read_bytes())["bob"]
    first = alice()
    print("Alice",first["bounds"]["history"][-1]/U,first["bounds"]["ram"]/U,flush=True)
    result = []
    for t in T:
        for pair in TARGET:
            q = find(t,pair) if write else saved[len(result)]["row"]
            b = budget(t,pair,q)
            loss = wall(t,pair)
            print(t,pair,len(q),b["radius"]/U,b["pressure"]/U,loss/10**12,flush=True)
            result.append(dict(height=t,prime=pair,row=q,bounds=b,collision_price=loss))
    save(dst,encoded(dict(inputs=src,unit=U,scale=SCALE,H=H,alice=first,bob=result)),write)


if __name__=="__main__":
    run(mode())
