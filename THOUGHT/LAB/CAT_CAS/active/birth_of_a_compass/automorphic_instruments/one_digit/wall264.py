"""Verify a nonlinear obstruction on the complement of every exception set.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wall264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from flint import arb
import numpy as np

from double261 import E,N,SCALE,cache,ball,bounds,X,Y
from sites262 import Frame
from pick263 import moment,DEN
from attacks264 import GRID
from grade261 import validate_point,Q,RADIUS
from grade254 import load,check
from worlds261 import series
from coherent262 import distance
from prices264 import UNIT,T,TARGET
from peel227 import lock,need,digest,mode,encoded,save

SRC = ("wall264.py","WALL264.md","attacks264.py","attacks264.json","grade254.py","double261.py",
       "double261.json","pick263.py","sites262.py","offer262.py","prices264.py","jet263.json",
       "worlds261.py","grade261.py","coherent262.py","peel227.py")
SAFE = GRID**2*99999//100000


def bank(f):
    raw = cache().read_bytes()
    need(digest(raw)==load("double261.json")["packet"]["sha256"],"Tape")
    tape = np.frombuffer(raw,"<i8")
    A = np.empty((N,len(f.ps)),dtype=np.int64)
    for i,tick in enumerate(tape):
        g,ph = f.sensor(i)
        need(abs(abs(g).log()-arb(int(tick)-SCALE)/SCALE)<=arb(1)/(2*SCALE),"Common path")
        A[i] = [int(((ph[p]/g).real*GRID+arb(1)/2).floor().unique_fmpz()) for p in f.ps]
    need(digest(tape.tobytes())==digest(raw) and abs(A).max()<=2*GRID,"Restore")
    return A


def guards():
    # A dot product charges every phase projection rounding before
    # testing the exact nonlinear log. There is no rounding of v,h
    # here. Their specified integers DEFINE the proposed worlds.
    linear = F(SAFE,GRID**2)+F(139,2*GRID)
    taylor = T*T/(2*(1-T))
    total = linear*E+taylor+F(1,2*SCALE)
    need((2*139+143)*GRID**2<2**63 and 0<T<1 and total<E,"Bound")
    prior = load("jet263.json")
    need(prior["arms"][0]["refined"]["ceiling"]==61192095,"Family")
    need(load("challenge263.json")["arms"][0]["uniform"]["ratio"]<UNIT//10,"Circle")
    return dict(relative=str(linear),limit=str(E),debit=str(total),
                units=10**24,ticks=bounds(ball(total),10**24)[1])


def direct(f,v):
    delta = {p:f.u[p]*ball(E*F(t,GRID)) for p,t in zip(f.ps,v,strict=True)}
    base = [int(X*UNIT),int(Y*UNIT)]
    roots = []
    for k in [1,-1]:
        poly = series({m:a+k*delta.get(m,0) for m,a in f.a.items()},f.f)
        z = complex((-k*sum(delta.values())/f.a2).sqrt())
        pair = [validate_point(poly,[round(Q*(float(X)+t.real)),round(Q*(float(Y)+t.imag))])
                for t in [z,-z]]
        if not all(pair) or distance(*pair)<=2*RADIUS or not all(
                distance(p,base)+1+RADIUS<UNIT//5 for p in pair):
            return dict(pass_direct=False)
        roots.append(pair)
    sums = [[x+y for x,y in zip(*pair,strict=True)] for pair in roots]
    gap = distance(*sums)//2-2*RADIUS
    return dict(reference=roots,lower=gap,pass_direct=gap>TARGET)


def certify(f,A,t,extra=False):
    v,h = t["point"][:-1],t["point"][-1]
    need(len(v)==139 and max(map(abs,v))<=GRID and abs(h)<=143*GRID,"Cube")
    sites = abs(A@np.array(v,dtype=np.int64)+GRID*h)
    support = np.flatnonzero(sites>SAFE).tolist()
    need(set(support)<=set(t["exception"]),"Unverified complement")
    need(DEN%GRID==0,"Point grid")
    y = [moment(f,[k*q*(DEN//GRID) for q in v]) for k in [1,-1]]
    floor = distance(*y)-4
    record = dict(exception=support,midpoints=y,lower=floor,passed=floor>TARGET,
                  safe_sites=N-len(support),max_safe=int(sites[sites<=SAFE].max()))
    if extra:
        test = direct(f,v)
        need(not test["pass_direct"] or test["lower"]<=floor+10,"Reference")
        record["direct"] = test
    return record


def run():
    data = load("attacks264.json")
    check(data["inputs"])
    bill = guards()
    f = Frame()
    A = bank(f)
    controls,verified = [],[]
    for item in data["controls"]:
        case = item["candidate"]
        if case is None:
            controls.append(dict(sites=len(item["ids"]),passed=False,reason="No witness proposed"))
            continue
        receipt = certify(f,A,case,True)
        need(not set(item["ids"]).intersection(receipt["exception"]),"Control sites")
        controls.append(dict(sites=len(item["ids"]),**receipt))
    mask = set()
    for t in data["pack"]["proposals"]:
        receipt = certify(f,A,t,True)
        if receipt["passed"]:
            block = set(receipt["exception"])
            need(block and not block&mask,"Overlap")
            mask |= block
        verified.append(receipt)
    count = sum(t["passed"] for t in verified)
    s = dict(minimum=count,met_five=count>=5,groups=[len(t["exception"]) for t in verified],
             lower=[t["lower"] for t in verified],opposition=[t["passed"] for t in controls],
             direct=[t["direct"]["pass_direct"] for t in verified])
    print("Adaptive wall",s,flush=True)
    return dict(controls=controls,groups=verified,summary=s,unit=UNIT,
                integer_bank=digest(A.astype("<i8").tobytes()),grid=GRID,charges=bill)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC+("challenge263.json",)}
    save("wall264.json",encoded(dict(inputs=src,**run())),write)
