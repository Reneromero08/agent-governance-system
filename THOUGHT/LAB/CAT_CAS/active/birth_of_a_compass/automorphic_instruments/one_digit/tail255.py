"""Audit reconstructed damped atom mass and the exploratory same-grid failures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from design254 import ratios
from spacing255 import MENU,N,R,UNIT,U,P,X,rows,convert
from curiosity251 import learn
from peel227 import digest,encoded,lock,mode,save,need

# Post-grade diagnostic on clean simulated input. No value from this
# calculation is an observation for the deployed routing policy.
def audit():
    rec = json.loads(lock("grades255.json"))["rows"][:76]
    ref = np.array([v["ref"] for v in rec],float)/U
    h,k,l = map(float,map(F,json.loads(lock("prices255.json"))["rules"]))
    d = np.array([list(map(int,r.split())) for r in lock("selected255.txt").splitlines()])/U
    t = MENU["quarter"]*np.arange(N)/2
    M = np.cos(np.outer(t,np.log(X)))
    w = np.kaiser(3069,12)[1534:]
    w[0] *= .5
    A = np.linalg.pinv(M*np.sqrt(w[:,None]),rcond=1e-7)*np.sqrt(w)
    A -= A.mean(axis=1)[:,None]
    g = A@d.T
    f = {F(1):np.ones(76)}
    atoms = {F(i*i+j*j,5) for i in range(2,19) for j in range(1,i)}
    rs = ratios()
    for i,r in enumerate(rs):
        if i:
            f[r] = sum(g[j]*np.log(float(y))*f[r/y] for j,y in enumerate(rs[:i+1])
                       if y>1 and r/y in f)/np.log(float(r))
    mass = [round(float(sum(abs(v[i]) for x,v in f.items() if x in atoms)-1)*10**8)
            for i in range(76)]
    top = sorted(range(76),key=lambda i:-mass[i])
    def moments(base):
        return np.array([d@np.array(r,float)/UNIT+b/UNIT for r,b in zip(*convert(base))]).T
    def tally(v):
        s,q,H,G = v.T
        y = (G-l*s*H/h)/k/2
        z = np.sqrt(2*q-s*s)*H/h/2
        err = np.abs(np.stack([y+z,y-z],axis=1)[:,:,None]-ref).max(axis=(1,2))
        return dict(worst=round(float(max(err))*10**8),
                    fails=np.flatnonzero(err>.03).tolist())
    tapers = {str(b):tally(moments(rows(M,b))) for b in (8,10,12,14,16,18,20,24,28,32,36)}
    # Project an approximate signal, then subtract the discrepancy
    # between this measured response and its formal coefficient.
    K = np.exp(-1j*np.outer(t,np.log(X)))
    j = [list(X).index(r) for r in R]
    V = moments(rows(M,12))
    scale = np.array([float(25/learn(64)[1][1]),float(625/learn(64)[2][1]),10.6**2,53**2])
    checks = {}
    for bound in [8,13,17,24,30,40,51,54,58,61,64]:
        vals = np.stack([f[x] if x in atoms and x<=bound else np.zeros(76) for x in rs])
        a,b,q,r = [vals[pos] for pos in j]
        model = np.array([a,b-a*a/2,q,r-a*q])
        leak = (A[j]@np.log(np.abs(K@vals))-model).T*scale
        checks[str(bound)] = tally(V-leak)
    need(len(top)==76 and tapers["12"]["fails"]==sorted(top[:2]),"Mass diagnostic")
    return dict(scale=10**8,estimated=mass,top=top[:5],tapers=tapers,truncations=checks)


if __name__=="__main__":
    write = mode()
    data = audit()
    print(data["top"],data["truncations"]["54"])
    pins = {k:digest(lock(k)) for k in ("design254.py","grades255.json","prices255.json",
            "selected255.txt","spacing255.py")}
    pins["tail255.py"] = digest(Path(__file__).read_bytes())
    save("tail255.json",encoded(dict(inputs=pins,**data)),write)
