"""Generate separate Gaussian lattice and Picard readings with perturbed spectral positions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


import json
from itertools import product
import subprocess

import numpy as np
from flint import arb,acb,ctx,acb_mat

from angular229 import TICKS
from drift231 import points,PARTS
from lattice229 import H,parameters
from picard230 import SEEDS,solve,extend,sum_rows
from produce230 import logs,RADIUS
from peel227 import HERE,need,mode,digest,lock,encoded,save

# Tolerances in parts per billion. The last block tests equal drift across designs.
GRID = {"four":(250,100),"neon":(40000,25000),
        "compact":(1000000,300000),"wide":(4000000,1000000)}
OFFSET = 192
SRC = ("POSITION_PLAN231.md","drift231.py","drift231.json","alias231.py","alias231.json",
       "panel231.py","blind231.py","angular229.py","lattice229.py","budget229.py","clocks230.py",
       "picard230.py","produce230.py","peel227.py")


def corners(length):
    if length==4:
        return tuple(product((-1,1),repeat=4))
    s = (1,-1,-1,1,-1,1,-1)
    need(length==len(s),"Unregistered size")
    return s,tuple(-v for v in s)


def layout():
    sites,plan = [],{}
    for key,(common,jitter) in GRID.items():
        base,_ = points(key)
        m = len(base)
        cache = {}
        def block(offsets):
            row = []
            for j,((n,t),e) in enumerate(zip(base,offsets,strict=True)):
                if (j,e) not in cache:
                    cache[j,e] = len(sites)
                    sites.append((n,t*(1+arb(e)/PARTS)))
                row.append(cache[j,e])
            return row
        plan[key] = dict(clean=[block((0,)*m)],
                         common=[block((s*common,)*m) for s in (-1,1)],
                         jitter=[block(tuple(v*jitter for v in pattern)) for pattern in corners(m)],
                         contrast=[block((s*1000000,)*m) for s in (-1,1)])
    return sites,plan


def lattice(key,sites):
    # No factorization and no local coefficients. The angular frequency
    # range of the hidden character is disjoint from the previous panels.
    p = [acb(x,y) for x in range(1,H+1) for y in range(H+1)]
    u = [v/abs(v) for v in p]
    w = [abs(v).log() for v in p]
    mat = acb_mat([[a**(-n)*(acb(-6,-t)*b).exp() for a,b in zip(u,w,strict=True)]
                   for n,t in sites]).transpose()
    tail = arb(1)/(2*H**4)
    rows = []
    for l,m,g in parameters(key):
        c = [a**(l+OFFSET)*acb(0,b*m/32).exp() for a,b in zip(u,w,strict=True)]
        v = acb_mat([c,[x.conjugate() for x in c]])*mat
        row = []
        for j in range(len(sites)):
            y = g*arb(2).log()
            for i in (0,1):
                y += (abs(v[i,j])+arb(0,tail)).log()
            need(y.is_finite(),"Nonpositive amplitude")
            a = int((y.mid()*TICKS+arb(1)/2).floor().unique_fmpz())
            need(abs(y-arb(a)/TICKS)<arb(3)/10**7,"Lattice enclosure")
            row.append(a)
        rows.append(row)
    return rows


def wave(sites):
    angular,t = np.array([(n,float(t)) for n,t in sites]).T
    rows = []
    for j,seed in enumerate(SEEDS[1:],1):
        w,checks = solve(seed)
        need(max(checks)<1e-8,"Sine solve")
        tab = extend(w,RADIUS)
        _,even,odd,z = sum_rows(tab,RADIUS,(0,))
        A = np.exp(-1j*np.outer(angular,np.angle(z))-np.outer(6+1j*t,np.log(abs(z))))
        y = [logs(A@(even+sign*odd),(j-3)*np.log(2)) for sign in (1,-1)]
        rows.append(y)
        print(seed,"done",flush=True)
    return rows


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {s:digest(lock(s)) for s in SRC}
    dst = "panel231.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--","POSITION_PLAN231.md"],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(dst))["seed"]
    need(len(seed) in (40,64),"Seed")
    sites,plan = layout()
    fresh = lattice(seed,sites)
    need(len(fresh)==len(set(map(tuple,fresh)))==48,"Fresh size")
    pairs = wave(sites)
    data = encoded(dict(inputs=src,seed=seed,ticks=TICKS,index=plan,fresh=fresh,pairs=pairs))
    save(dst,data,write)
    print("Positions",len(sites),"hash",digest(data))


if __name__=="__main__":
    run(mode())
