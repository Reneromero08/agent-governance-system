"""Bound the first two orders together for every possible complex mean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh joint266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from math import factorial
from flint import arb,acb,arb_mat
from codec265 import solve,subset,take
from prices264 import C,E,CAP,bounds,UNIT,AXES,ball
from angle264 import verify,geometry,Family,objective,circle,TARGET
from wire266 import SRC as BASE
from grade254 import load,check
from peel227 import save,mode,need,digest,encoded,lock

SRC = BASE+("wire266.json","joint266.py","fan262.py","double261.py")
P = 139
PREC = 10**8


def read(m,time,proof):
    t,w = take(time),take(proof)
    ids = [t(14) for _ in range(t(9))]
    t()
    need(ids and sorted(set(ids))==ids and ids[-1]<10240,"Site order")
    n = len(ids)
    angles = [w(8) for _ in range(w(4))]
    m.extend(ids)
    rows,systems = [],[]
    for c in m.targets+[objective(m.f,k) for k in angles]:
        if w(1):
            size = w(7)
            need(1<=size<=n,"Basis")
            I,J = subset(w,n,size),subset(w,P,size-1)
            row = solve(m,ids,c,I,J)
            systems.append((I,J))
        else:
            bitmap = [w(1) for j in ids]
            row = [w(40,True) if b else 0 for b in bitmap]
            systems.append(None)
        rows.append(row)
    w()
    return ids,angles,rows,systems


def kernel(f):
    # P_ei(z) through degree three via division by F(z)/z^2.
    a = [sum(v*(-f.f[j])**(h+2) for j,v in f.a.items())/factorial(h+2)
         for h in range(4)]
    need(abs(a[0])>0 and a[0].overlaps(f.a2) and a[1].overlaps(f.a3),"Base")
    polys = []
    for p in f.ps:
        b = []
        for h in range(4):
            v = ball(E)*f.u[p]*(-f.f[p])**h/factorial(h)
            b.append((v-sum(a[r]*b[h-r] for r in range(1,h+1)))/a[0])
        polys.append(b)
    need(len(polys)==P,"Coordinates")
    return [[sum(x[j]*y[3-j] for j in range(4))/(2*C*ball(E))
             for y in polys] for x in polys]


def bound_rows(W,res):
    # Return bounds in ticks of the DIAMETER, with slopes shared by
    # all the rows. The secant remains valid for any chosen slope.
    top = naive = arb(0)
    tilt = [arb(0) for _ in range(P)]
    credit = [arb(0) for _ in range(P)]
    for Q,cost,residual in [(W,ball(CAP),False),(res,arb(1),True)]:
        for i in range(Q.nrows()):
            b = Q[i,0]
            u = [Q[i,j+1] for j in range(P)]
            r = sum(map(abs,u)).upper()
            s = float(b)/float(r) if float(r)>0 else 0.
            s = arb(round(max(-1.,min(1.,s))*PREC))/PREC
            naive += cost*(abs(b)+r)
            top += cost*(r+abs(b-s*r))
            for j,z in enumerate(u):
                tilt[j] += cost*s*z
            if residual:
                credit[i] = max(arb(0),(abs(b)-r).lower())
    affine = top+sum(map(abs,tilt))
    diamond = top+sum(max(arb(0),(abs(x)-y).upper()) for x,y in zip(tilt,credit,strict=True))
    up = lambda x: bounds(x*2*C*ball(E),UNIT)[1]
    return dict(triangle=up(naive),secant=up(affine),joint=up(diamond),
                active=sum(1 for x in credit if x>0))


def mixed(m,ids,k,H,sets):
    c = objective(m.f,k)
    rot = acb(0,-arb.pi()*k/256).exp()
    Z = arb_mat([[x]+[(rot*u).real for u in h] for x,h in zip(c,H,strict=True)])
    I,J = sets
    R = [m.bank[ids[i]] for i in I]
    M = arb_mat([[row[j] for row in R] for j in J]+[[1]*len(R)])
    Y = arb_mat([[Z[j,l] for l in range(P+1)] for j in J]+[[0]*(P+1)])
    W = M.solve(Y)
    # The last row is *defined* by the other rows. Exact gain
    # cancellation is structural, independent of inversion accuracy.
    for i in range(P+1):
        W[len(I)-1,i] = -sum(W[j,i] for j in range(len(I)-1))
    res = Z-arb_mat(R).transpose()*W
    return bound_rows(W,res)


def higher(m,ids,rows,lines,bill):
    f = m.f
    caps,_ = m.strips(ids,rows[:5])
    amp = arb(caps[8]**2+caps[9]**2).sqrt()/UNIT
    _,q = circle(f.a,f.f,f.u,arb(1)/5,f.a2,f.a3,geometry(lines)[0],amp)
    rho = bounds(m.mass*UNIT/q["margin"],UNIT)[1]
    need(0<rho<UNIT//10,"Disk")
    b = arb(rho)/UNIT
    tail = arb(q["q"])*b**6/(5*(1-b)*UNIT)
    parts = bill["pieces"]
    return ((parts[1]+999999)//1000000,
            (sum(parts[2:])+999999)//1000000+bounds(tail,UNIT)[1])


def grade(m,H,time,proof):
    ids,angles,rows,systems = read(m,time,proof)
    bill,lines = verify(m,ids,rows[:5],list(zip(angles,rows[5:],strict=True)))
    quadratic,rest = higher(m,ids,rows,lines,bill)
    order = [k*32 for k in AXES[:3]]+angles
    reports = {}
    for k,system in zip(order,systems[:3]+systems[5:],strict=True):
        old = 2*lines[k]+quadratic
        if system is None:
            r = dict(triangle=old,secant=old,joint=old,active=0,literal=True)
        else:
            r = mixed(m,ids,k,H,system)
        reports[k] = dict(r,old=old)
    totals = {}
    for method in ("triangle","secant","joint"):
        strips = {k:min(r[method],r["old"]) for k,r in reports.items()}
        val,axis,count = geometry(strips)
        cost = bounds(val,UNIT)[1]+rest
        totals[method] = dict(upper=min(cost,bill["upper"]),strips=strips,
                              worst=axis,vertices=count,separate=cost)
    t = totals["joint"]["upper"]
    charge = [len(time),len(proof),63*len(ids),81]
    padded = [8*((j+7)//8) for j in charge]
    s = dict(count=len(ids),original=bill["upper"],triangle=totals["triangle"]["upper"],
             secant=totals["secant"]["upper"],joint=t,passes=t<=TARGET,
             improved=sum(r["joint"]<r["secant"] for r in reports.values()),
             deliver=t+2<=TARGET,cost=charge,padded=padded,first=sum(padded),
             repeat=sum(padded[2:]),quadratic=quadratic,higher=rest)
    print("Complex enclosure",s,flush=True)
    return dict(summary=s,rows=reports,methods=totals,prior=bill,ids=digest(encoded(ids)))


def run():
    t = load("wire266.json")
    check(t["inputs"])
    m = Family()
    H = kernel(m.f)
    trials = [grade(m,H,p["time"],p["proof"]) for p in t["packets"]]
    return dict(trials=trials,target=TARGET)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("joint266.json",encoded(dict(inputs=src,**run())),write)
