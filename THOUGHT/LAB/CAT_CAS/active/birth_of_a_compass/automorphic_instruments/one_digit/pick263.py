"""Report a midpoint from 308 off-center integers with an unknown log offset.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from math import factorial
from warnings import catch_warnings,simplefilter

import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from flint import arb,acb
from sites262 import Frame
from double261 import E,SCALE,bounds,ball
from grade254 import load,check
from peel227 import need,encoded,digest,lock,save,mode

SRC = ("PICK263.md","pick263.py","sites262.py","double261.py","offer262.py",
       "opt263.json","jet263.json","off263.json","grade254.py","peel227.py")
UNIT = 10**12
ORDER = 10
DEN = 10**12
ENVELOPE = 61192095


def moment(f,v):
    # Taylor division at the exact double root, independent of
    # any displaced root or polynomial root finder.
    M = ORDER*2
    series = [sum(a*(-f.f[m])**(i+2) for m,a in f.a.items())/factorial(i+2) for i in range(M)]
    d = {p:f.u[p]*ball(E*F(n,DEN)) for p,n in zip(f.ps,v,strict=True)}
    quot = []
    for i in range(M):
        u = sum(z*(-f.f[p])**i for p,z in d.items())/factorial(i)
        quot.append((u-sum(quot[j]*series[i-j] for j in range(i)))/series[0])
    accum = acb(0)
    prod = [acb(1)]+[acb(0)]*(M-1)
    for n in range(1,ORDER+1):
        prod = [sum(prod[j]*quot[i-j] for j in range(i+1)) for i in range(M)]
        accum += (-1)**n*prod[2*n-1]/(2*n)
    # b <= 1/10. Radius 1/5 and the factor 1/2 for the mean.
    tail = arb(1)/(10*(ORDER+1)*10**(ORDER+1))*10/9
    answer = [int((part*UNIT+arb(1)/2).floor().unique_fmpz())
              for part in (accum.real,accum.imag)]
    need(UNIT*(abs(accum-acb(*answer)/UNIT)+tail)<2,"Rounding")
    return answer


def propose(Y,M):
    m,n = M.shape
    data = np.array([float(y) for y in Y])
    # h is a free scaled offset relative to the first reading.
    A = np.column_stack((M,np.ones(m)))
    design = np.column_stack((np.vstack((A,-A)),-np.ones(2*m)))
    with catch_warnings():
        simplefilter("ignore",OptimizeWarning)
        sol = linprog(np.r_[np.zeros(n+1),1.0],A_ub=design,b_ub=np.r_[data,-data],
                      bounds=[(-1,1)]*n+[(None,None),(0,None)],method="highs-ipm",
                      options=dict(threads=1,parallel=False,primal_feasibility_tolerance=1e-10,
                                   dual_feasibility_tolerance=1e-10))
    need(sol.success,"No proposal")
    return [round(float(x)*DEN) for x in sol.x[:-1]]


def respond(f,packet,ids):
    need(len(packet)==len(ids)==308,"Protocol")
    # All log differences formed before floating conversion.
    before = digest(encoded(packet))
    center = packet[0]
    data = [tick-center for tick in packet]
    rows = []
    for j in ids:
        g,phase = f.sensor(j)
        rows.append((abs(g).log(),[(phase[p]/g).real for p in f.ps]))
    Y = [(arb(t)/SCALE-(log-rows[0][0]))/ball(E)
         for t,(log,row) in zip(data,rows,strict=True)]
    M = np.array([[float(v) for v in row] for log,row in rows])
    quote = propose(Y,M)
    v,h = quote[:-1],quote[-1]
    need(len(v)==139 and max(map(abs,v))<=DEN,"Cube")
    err = max(abs(y-(h+sum(a*i for a,i in zip(row,v,strict=True)))/DEN).upper()
              for y,(_,row) in zip(Y,rows,strict=True))
    t = E*len(v)*100/99
    cap = 1+(t*t/(2*(1-t))+F(1,2*SCALE))/E
    need(err<ball(cap),"Recheck failed")
    ans = moment(f,v)
    need(all(-2**39<=i<2**39 for i in ans),"Range")
    code = "1"+"".join(f"{i+2**39:040b}" for i in ans)
    need(len(code)==81 and [int(code[j:j+40],2)-2**39 for j in (1,41)]==ans,"Codec")
    need([t+center for t in data]==packet and digest(encoded(packet))==before,"Return")
    return dict(ok=True,offset=ans,code=code,proposal=quote,bound=ENVELOPE+2,
                error=bounds(err,UNIT)[1],allowed=bounds(ball(cap),UNIT)[0])


def run():
    plan = load("opt263.json")["arms"][0]
    jet = load("jet263.json")
    check(jet["inputs"])
    need(jet["arms"][0]["summary"]["jet"]==ENVELOPE,"Different theorem")
    f = Frame()
    ids = plan["schedule"]
    t = load("off263.json")
    need(t["schedule"]==digest(encoded(ids)),"Order")
    result = []
    for values in t["packets"]:
        try:
            item = respond(f,values,ids)
        except (ValueError,ArithmeticError) as exc:
            item = dict(ok=False,reason=str(exc),code="0"*81)
        print("Accepted",item["ok"],item.get("offset"),item.get("reason"),flush=True)
        result.append(dict(key=digest(encoded(values)),**item))
    return dict(rows=result,unit=UNIT,den=DEN,sites=len(ids),depth=27*len(ids),
                bits=63*len(ids),output=81)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("pick263.json",encoded(dict(inputs=src,**run())),write)
