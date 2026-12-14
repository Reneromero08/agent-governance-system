"""Generate Gaussian lattice readings and both Picard orientations on finite angular bands.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import subprocess
from flint import arb,acb,acb_mat,ctx

from angular229 import TICKS
from lattice229 import H,parameters
from panel231 import wave
from peel227 import HERE,need,mode,digest,lock,encoded,save
from search232 import HEIGHT

OFFSET = 384
CHECKS = (18,23,99,343)
SRC = ("BAND_PLAN232.md","search232.py","search232.json","bound232.py","bound232.json",
       "panel232.py","blind232.py","panel231.py","angular229.py","lattice229.py",
       "picard230.py","produce230.py","peel227.py")


def layout(designs):
    sites,plan = [],{}
    for d in designs:
        if d["cap"] not in CHECKS:
            continue
        nums = sorted({s*m for m,w in d["row"] for s in (-1,1)})
        t = arb(d["height"])/HEIGHT
        plan[str(d["cap"])] = list(range(len(sites),len(sites)+len(nums)))
        sites.extend((4*m,t) for m in nums)
    need(list(map(int,plan))==list(CHECKS),"Incomplete schedule")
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


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {s:digest(lock(s)) for s in SRC}
    dst = "panel232.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--","BAND_PLAN232.md"],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(dst))["seed"]
    need(len(seed) in (40,64),"Seed")
    sites,plan = layout(json.loads(lock("search232.json"))["rows"])
    # Hold at most 48 columns of lattice twists at a time.
    fresh = [[] for _ in range(48)]
    for i in range(0,len(sites),48):
        for dst_row,block in zip(fresh,lattice(seed,sites[i:i+48]),strict=True):
            dst_row.extend(block)
        print("Lattice columns",len(fresh[0]),flush=True)
    need(len(fresh)==len(set(map(tuple,fresh)))==48,"Fresh size")
    pairs = wave(sites)
    data = encoded(dict(inputs=src,seed=seed,ticks=TICKS,index=plan,fresh=fresh,pairs=pairs))
    save(dst,data,write)
    print("Positions",len(sites),"hash",digest(data))


if __name__=="__main__":
    run(mode())
