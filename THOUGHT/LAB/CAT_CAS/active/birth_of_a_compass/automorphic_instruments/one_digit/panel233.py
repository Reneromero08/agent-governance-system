"""Generate disjoint angular readings from Gaussian lattice sums and lifted Picard waves.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh panel233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
import subprocess
from flint import arb,acb,acb_mat,ctx
from angular229 import TICKS
from lattice229 import H,parameters
from panel231 import wave
from peel227 import HERE,digest,encoded,lock,mode,need,save

OFFSET = 576
SRC = ("ANCHOR_PLAN233.md","instrument233.py","instrument233.json","panel233.py","blind233.py",
       "panel231.py","blind232.py","angular229.py","lattice229.py","search232.py",
       "produce230.py","picard230.py","peel227.py")


def layout(data):
    alice = sorted({(50,s*m) for m,w in data["alice"]["design"]["row"] for s in (-1,1)})
    bob = sorted({(r["height"],s*m) for r in data["bob"] for m,w in r["row"] for s in (-1,1)})
    need(len(alice)==8 and not {abs(m) for _,m in alice}&{abs(m) for _,m in bob},"Overlap")
    need((50,1) in bob and (50,-1) in bob,"Pilot angles")
    return alice,bob


def lattice(cases,sites):
    # No factorization and no local coefficients. The angular frequency
    # range of the hidden character is disjoint from the previous panels.
    p = [acb(x,y) for x in range(1,H+1) for y in range(H+1)]
    u = [v/abs(v) for v in p]
    w = [abs(v).log() for v in p]
    mat = acb_mat([[a**(-n)*(acb(-6,-t)*b).exp() for a,b in zip(u,w,strict=True)]
                   for n,t in sites]).transpose()
    tail = arb(1)/(2*H**4)
    rows = []
    for l,m,g in cases:
        c = [a**l*acb(0,b*m/32).exp() for a,b in zip(u,w,strict=True)]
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
    dst = "panel233.json"
    if write:
        seed = subprocess.check_output(["git","log","-1","--format=%H","--diff-filter=A",
                                        "--","ANCHOR_PLAN233.md"],cwd=HERE,text=True).strip()
    else:
        seed = json.loads(lock(dst))["seed"]
    need(len(seed) in (40,64),"Seed")
    alice,bob = layout(json.loads(lock("instrument233.json")))
    sites = [(4*m,arb(t)/1000) for t,m in alice+bob]
    # Only ten shared-state readings per trial. Last state has mirror symmetry.
    anchors = lattice([(4,32,0),(-4,32,0),(0,0,0)],sites[:8]+[(-4,arb(1)/20),(4,arb(1)/20)])
    cases = [(l+OFFSET,m,g) for l,m,g in parameters(seed)]
    fresh = [[] for _ in range(48)]
    for i in range(0,len(sites),32):
        for row,block in zip(fresh,lattice(cases,sites[i:i+32]),strict=True):
            row.extend(block)
        print("Lattice columns",len(fresh[0]),flush=True)
    need(len(fresh)==len(set(map(tuple,fresh)))==48,"Fresh size")
    pairs = wave(sites)
    data = encoded(dict(inputs=src,seed=seed,ticks=TICKS,alice=alice,bob=bob,
                        anchors=anchors,fresh=fresh,pairs=pairs))
    save(dst,data,write)
    print("Positions",len(sites),"hash",digest(data))


if __name__=="__main__":
    run(mode())
