"""Produce held-out angular readings by summing over Gaussian integers without factoring them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lattice229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from hashlib import sha256
import json
import subprocess

from flint import arb,acb,acb_mat,ctx
from peel227 import HERE,digest,encoded,lock,mode,need,save

H = 48
SITES = (0,40,80,120,286,572,858,1144)
UNIT = 10**14


def registration():
    h = subprocess.check_output(["git","log","-1","--diff-filter=A","--format=%H","--",
                                 "ANGULAR_PLAN229.md"],cwd=HERE).decode().strip()
    need(len(h) in (40,64) and bytes.fromhex(h),"Registration")
    return h


def parameters(seed):
    for j in range(48):
        b = sha256(bytes.fromhex(seed)+bytes([j])).digest()
        yield 4*(j+1),1+int.from_bytes(b[:2],"big")%4096,b[2]%17-8


def produce(seed):
    ctx.prec = 160
    ctx.threads = 1
    # One representative per unit orbit inside the square. No prime input.
    points = [acb(x,y) for x in range(1,H+1) for y in range(H+1)]
    h = list(map(abs,points))
    unit = [z/r for z,r in zip(points,h,strict=True)]
    l = [r.log() for r in h]
    def twist(j):
        t = arb.pi()*j/(30*arb(5).log())
        return [u.conjugate()**12*(-acb(6,t)*v).exp() for u,v in zip(unit,l,strict=True)]
    mat = acb_mat([twist(j) for j in SITES]).transpose()
    tail = arb(1)/(2*H**4)
    rows = []
    for power,m,g in parameters(seed):
        w = [u**power*acb(0,v*m/32).exp() for u,v in zip(unit,l,strict=True)]
        values = acb_mat([w,[a.conjugate() for a in w]])*mat
        row = []
        for j in range(len(SITES)):
            y = g*arb(2).log()
            for k in range(2):
                y += (abs(values[k,j])+arb(0,tail)).log()
            need(y.is_finite(),"Nonpositive magnitude")
            a = int((y.mid()*UNIT+arb(1)/2).floor().unique_fmpz())
            need(abs(y-arb(a)/UNIT)<arb(3)/10**7,"Sum error")
            row.append(a)
        rows.append(row)
    return rows


def run(write):
    src = {n:digest(lock(n)) for n in ("ANGULAR_PLAN229.md","lattice229.py")}
    if write:
        seed = registration()
    else:
        seed = json.loads(lock("readings229.json"))["seed"]
    rows = produce(seed)
    data = encoded(dict(inputs=src,seed=seed,sites=SITES,scale=UNIT,rows=rows))
    print("Lattice logs",len(rows)*len(SITES),digest(data))
    save("readings229.json",data,write)


if __name__=="__main__":
    run(mode())
