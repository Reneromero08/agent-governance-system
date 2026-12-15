"""Compute and challenge the three-action rule learned on the enlarged window menu.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh menu255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from contextlib import contextmanager
from fractions import Fraction as F
from math import lcm, sqrt
from pathlib import Path

import observer255 as obs
from grade255 import (load, score, Instrument, attack_basis, NOISE, U, signs, disturb,
                      PATTERNS, N, P, borrow, lookup)
from gradecool255 import cube
from route255 import cooler
from transfer252 import D, discover
from window255 import full, MENU, GRIDS, R
from peel227 import mode, need, digest, encoded, lock, save


@contextmanager
def decoder(reader):
    old = obs.rows
    try:
        obs.rows = lambda p,m: reader
        yield
    finally:
        obs.rows = old


def colder(reader):
    vs,offsets = reader
    def rescale(z,r):
        t = [round(sqrt(r)*w) for w in z]
        t[0] = -sum(t[1:])
        return tuple(t)
    return tuple(rescale(z,r) for z,r in zip(vs,R,strict=True)),offsets


def separate(pair):
    # A common mask for BOTH readers at real part five. It kills the
    # six supporting rows and moves each output by more than .06 per
    # step among -1,0,+1. Each decoder can accept at most one step.
    A = [w for (rows,_) in pair for w in rows[:3]]
    g,h = [rows[-1] for rows,_ in pair]
    z = [1 if t>=0 else -1 for t in g]
    def dot(x,y):
        return sum(a*b for a,b in zip(x,y,strict=True))
    mat = [[F(dot(x,y)) for y in A+[z]] for x in A]
    for i in range(len(A)):
        pivot = mat[i][i]
        need(pivot>0,"Dependent rows")
        mat[i] = [t/pivot for t in mat[i]]
        for j in range(len(A)):
            if i!=j:
                mat[j] = [u-mat[j][i]*v for u,v in zip(mat[j],mat[i],strict=True)]
    c = [a[-1] for a in mat]
    k = lcm(*(x.denominator for x in c))
    v = [int(k*x) for x in c]
    w = [k*t-dot(v,a) for t,a in zip(z,zip(*A),strict=True)]
    need(all(dot(a,w)==0 for a in A) and all(sum(a)==0 for a in A+[g,h]),"Support")
    size = max(map(abs,w))
    d = abs(discover(P,64)[1])
    shifts = [F(abs(dot(w,u))*NOISE,size*D)/(2*d) for u in (g,h)]
    need(min(shifts)-F(1,U)>F(6,100),"Two answers can straddle a step")
    return dict(mask=digest(encoded(w)),divisor=str(size),coefficients=list(map(str,c)),
                move_ticks=[int(t*U)-1 for t in shifts])


def joint(x,ref,pair,b):
    # Try each sign vector on both decoders, then independently
    # reconstruct the exact common tape at the winning direction.
    instruments = []
    for reader in pair:
        with decoder(reader):
            instruments.append(Instrument(x,P,"selected"))
    vecs = [w for r in instruments for w in attack_basis(r)]
    choices = []
    for j,w in enumerate(vecs):
        for s in (-1,1):
            losses = [score(r.test(w,F(s*NOISE,2**b)),ref)["best"] for r in instruments]
            choices.append((min(losses),j,s))
    loss,j,s = max(choices)
    need(loss>3*U//100 and max(map(abs,vecs[j]))<=1,"No shared failure")
    z = [t+a*F(s*NOISE,2**b) for t,a in zip(x,vecs[j],strict=True)]
    y = [t-z[0] for t in z]
    outcomes = []
    for reader in pair:
        with decoder(reader):
            outcomes.append(score(obs.point(y,P,"selected"),ref))
    need(loss==min(r["best"] for r in outcomes),"Different witness")
    return dict(depth=b,index=j,sign=s,mask=digest(encoded(vecs[j])),loss=loss,both=outcomes)


def action(pilot):
    # The policy receives only the noisy packet. The shared decoder
    # and this table were selected after Study 255 had been graded.
    quote = obs.decide(pilot,"selected")["raw"]
    return {0:(4,0),1:(4,1),2:(5,5),3:(5,5)}.get(quote)


def audit():
    simple = full(MENU["quarter"])
    original = obs.rows(P,"selected")
    warm = (simple,original)
    cold = (colder(simple),cooler())
    gap = separate(cold)
    observations = [list(map(int,s.split())) for s in lock(GRIDS["selected"]).splitlines()]
    redirected = load("cool255.json")["clean"]
    refs = load("grades255.json")["rows"][:76]
    table = load("six255.json")["rows"]
    t = load("window255.json")["tests"]["selected_six"]
    need(digest(encoded(simple))==t["reader"],"Reader binding")
    records = []
    for i,(x,rec,wave) in enumerate(zip(observations,table,refs,strict=True)):
        need(i==rec["id"]==wave["id"],"Order")
        low,high = rec["pilot"]["raw"]
        need(low==high and low in range(4),"Pilot pricing not constant")
        ref = wave["ref"]
        extra = {}
        if low<2:
            target = (4,low)
            need(lookup(rec["cost"],low)=="pass","Uncertified warm")
            if low==1:
                extra["attack"] = joint(x,ref,warm,0)
        else:
            target = (5,5)
            need(rec["clean"]["state"]==wave["clean"]["state"]=="miss","Clean")
            z = redirected[str(i)]
            with decoder(cold[0]):
                costs = cube(z,ref)
            need(lookup(costs,5)=="pass","Uncertified cold")
            extra = dict(attack=joint(z,ref,cold,4),cold=costs)
        trials = []
        for pat in PATTERNS:
            if pat=="random":
                v = signs("pilot/"+str(i))
            else:
                sign = -1 if pat.startswith("minus") else 1
                v = [sign if a>=0 else -sign for a in simple[0][1 if pat[-1]=="Q" else 3]]
            pilot = disturb(x,v,0)
            with decoder(simple):
                chosen = action(pilot)
            need(chosen==target,"Routing")
            s,d = chosen
            source = x if s==4 else redirected[str(i)]
            paid = pilot if not d else disturb(source,signs("final/"+str(i)+"/"+pat),d)
            with decoder(warm[0] if s==4 else cold[0]):
                ticket = borrow(paid,"selected")
            verdict = score(ticket["pair"],ref)
            need(verdict["state"]=="pass","Trial failure")
            trials.append(dict(pattern=pat,pilot=digest(encoded(pilot)),verdict=verdict,**ticket))
        records.append(dict(id=i,quote=low,action=target,trials=trials,**extra))
    depths = [r["action"][1] for r in records]
    counts = {d:depths.count(d) for d in sorted(set(depths))}
    need(counts=={0:68,1:6,5:2},"Cost")
    return dict(scale=U,obstruction=gap,counts=counts,rows=records,extra=N*sum(depths),
                readings=N*(len(records)+sum(bool(d) for d in depths)))


if __name__=="__main__":
    write = mode()
    data = audit()
    print(data["counts"],data["readings"],data["extra"],data["obstruction"]["move_ticks"])
    pins = {f:digest(lock(f)) for f in ("window255.py","window255.json","grade255.py","grades255.json",
            "cube254.py","observer255.py","gradecool255.py","cool255.json","route255.py",
            "collect255.py","six255.py","six255.json",GRIDS["selected"])}
    pins["menu255.py"] = digest(Path(__file__).read_bytes())
    save("menu255.json",encoded(dict(inputs=pins,**data)),write)
