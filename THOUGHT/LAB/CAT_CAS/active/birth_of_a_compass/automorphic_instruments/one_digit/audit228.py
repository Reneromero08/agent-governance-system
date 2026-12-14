"""Independently replay the three joint designs with real balls and check the short-grid adversary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from math import comb
import json

from flint import arb, arb_mat, ctx
from joint228 import P,Q,PACKETS,CASES,HIGH
from peel227 import HERE, SCALE, digest, encoded, mode, need, save


def window(A,m):
    size = A*m
    nums = []
    for k in range(3*(size-1),-1,-1):
        v = sum((-1)**u*comb(6,u)*comb(k-u*size+5,5) for u in range(3) if k>=u*size)
        nums.append(2*v if nums else v)
    need(sum(nums)==size**6,"Mass")
    return [arb(n)/size**6 for n in nums]


def matrices(A,m):
    q = [arb(t) for t in Q]
    ns = q+[q[j]**k for j,k in HIGH]
    x = [n.log() for n in ns]
    factor = [n**(arb(7)/5) for n in ns]
    def h(v):
        return ((m*v).sin_pi()/(m*A*(v/A).sin_pi()))**6
    def entry(i,j):
        match = arb(1) if i==j else h(x[i]-x[j])
        high = arb(1) if i==j==0 else h(x[i]+x[j])
        return factor[i]*(match+high)/(2 if i==0 else 1)/factor[j]
    gram = arb_mat([[entry(i,j) for j in range(len(Q))] for i in range(len(Q))])
    powers = arb_mat([[entry(i,len(Q)+j) for j in range(len(HIGH))] for i in range(len(Q))])
    return gram,powers


def samples(A,m,cert):
    w = window(A,m)
    data = []
    for f in PACKETS:
        entries = (HERE/f).read_text().splitlines()
        data.append([arb(int(v))/SCALE for v in entries[:len(w)*(132//A):132//A]])
    if A==66:
        from joint228 import operators
        signs = [1 if v>0 else -1 for v in operators(A,m)[0][Q.index(149)]]
        need(digest(bytes(x+1 for x in signs))==cert["signs"],"Signs")
        for d in (1,-1):
            a,b = (-(1+s*d*arb(9999)/10**9).log() for s in (1,-1))
            data.append([a if x>0 else b for x in signs])
    Y = arb_mat(data).transpose()
    rows = []
    for i,q in enumerate(Q):
        freq = 2*arb(q).log()/A
        gain = (2 if i else 1)*arb(q)**(arb(7)/5)
        rows.append((arb_mat([[v*gain*(freq*j).cos_pi() for j,v in enumerate(w)]])*Y).entries())
    return rows


def clip(t,cap):
    if t<-cap:
        return -cap
    if t>cap:
        return cap
    need(abs(t)<cap,"Clipping boundary")
    return t


def fitted(gram,powers,y):
    caps = [arb(q)**(arb(7)/64)+arb(q)**(-arb(7)/64) for q in Q]
    linear = gram.solve(y).entries()
    x = linear
    for _ in range(5):
        xs = [clip(v,c) for v,c in zip(x,caps,strict=True)]
        series = []
        for j,k in HIGH:
            a,b = arb(2),xs[j]
            for _ in range(1,k):
                a,b = b,b*xs[j]-a
            series.append(b/k)
        x = gram.solve(y-powers*arb_mat([series]).transpose()).entries()
    return linear,[clip(v,c) for v,c in zip(x,caps,strict=True)]


def run(write):
    ctx.threads = 1
    ctx.prec = 160
    paths = ("audit228.py","joint228.py","joint228.json","bound228.json",*PACKETS)
    src = {n:digest((HERE/n).read_bytes()) for n in paths}
    pred = json.loads((HERE/"joint228.json").read_bytes())["rows"]
    cert = json.loads((HERE/"bound228.json").read_bytes())["certificate"]
    results = {}
    for base,(A,m) in CASES.items():
        gram,powers = matrices(A,m)
        rows = samples(A,m,cert)
        for label in (("short","plus","minus") if base=="short" else (base,)):
            worst = arb(0)
            for i,name in enumerate(PACKETS):
                y = arb_mat([[r[i]+(r[5] if label=="plus" else r[6] if label=="minus" else 0)]
                             for r in rows])
                for arm,x in zip(("linear","joint"),fitted(gram,powers,y),strict=True):
                    for j,p in enumerate(P):
                        e = abs(x[j+1]-arb(pred[name][label][arm][j])).upper()
                        worst = max(e,worst)
            need(worst<arb("1e-10"),"Arithmetic disagreement")
            results[label] = int((worst*10**15).ceil().unique_fmpz())
            print(label,results[label],"units of 1e-15",flush=True)
    save("audit228.json",encoded(dict(inputs=src,units="1e-15",limits=results)),write)


if __name__=="__main__":
    run(mode())
