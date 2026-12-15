"""Charge residuals of sparse joint designs before evaluating any reading.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pool264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from warnings import catch_warnings,simplefilter

from flint import arb
import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from sites262 import Frame
from double261 import E,SCALE,ball,bounds
from offer262 import C
from cut262 import TARGET,UNIT,radius
from fan262 import circle
from jet263 import coefficients,terms
from grade254 import load
from peel227 import need

D = 10**12
AXES = (1,4,7,8,9)
SCALE_PRICE = 10**18
SRC = ("PLAN264.md","prices264.py","sites262.py","double261.py","offer262.py",
       "cut262.py","fan262.py","jet263.py","grade254.py","peel227.py")
T = E*139*100/99
CAP = 1+(T*T/(2*(1-T))+F(1,2*SCALE))/E
need(T<1 and CAP<F(1000008,10**6),"Log interpolation")


def centering(v):
    # Emit only signed integer prices with exact gain cancellation.
    row = [round(float(y)*D) for y in v]
    i = max(range(len(row)),key=lambda j:abs(row[j]))
    row[i] -= sum(row)
    return row


def fit(mat,c):
    n = mat.shape[1]
    g = np.column_stack((mat,np.ones(len(mat))))
    with catch_warnings():
        simplefilter("ignore",OptimizeWarning)
        # The simplex solver reported status 15 (feasible, unknown)
        # on the original shared run. Record all fallbacks and
        # recheck their rounded prices identically.
        attempts = []
        for method,tol in (("highs-ds",1e-9),("highs-ipm",1e-9),("highs-ds",1e-7)):
            sol = linprog(-np.r_[c,0.],A_ub=np.vstack((g,-g)),b_ub=np.full(2*len(g),float(CAP)),
                          bounds=[(-1,1)]*n+[(None,None)],method=method,
                          options=dict(threads=1,parallel=False,primal_feasibility_tolerance=tol,
                                       dual_feasibility_tolerance=tol))
            if sol.success:
                break
            attempts.append([method,str(tol),sol.message])
    need(sol.success,"Price proposal "+sol.message)
    a,b = np.split(sol.ineqlin.marginals,2)
    return centering(b-a),attempts


class Family:
    def __init__(self):
        self.f = Frame()
        f = self.f
        need(len(f.ps)==139 and all(2*p>4624 for p in f.ps),"Model")
        self.targets = [f.price(k) for k in AXES]
        self.obj = np.asarray([[float(x) for x in c] for c in self.targets])
        self.bank = {}
        self.mat = {}
        self.failures = []
        self.prior,self.affine = coefficients(f)
        r = arb(1)/5
        self.mass = ball(E)*sum(abs(f.u[p])*(r*abs(arb(33)/10-f.f[p])).exp() for p in f.ps)

    def extend(self,ids):
        for j in ids:
            if j not in self.bank:
                self.bank[j] = self.f.row(j)
                self.mat[j] = np.array([float(x) for x in self.bank[j]])

    def propose(self,ids):
        self.extend(ids)
        a = np.stack([self.mat[j] for j in ids])
        rows = []
        for k,c in zip(AXES,self.obj,strict=True):
            row,problems = fit(a,c)
            if problems:
                self.failures.append(dict(ids=ids,axis=k,problems=problems))
            rows.append(row)
        return rows

    def strips(self,ids,rows):
        self.extend(ids)
        need(ids and sorted(set(ids))==ids and min(ids)>=0 and max(ids)<10240,"Schedule")
        caps = [0]*10
        debt = []
        for k,c,w in zip(AXES,self.targets,rows,strict=True):
            need(len(w)==len(ids) and sum(w)==0 and all(type(t)==int for t in w),"Gain")
            y = [(self.bank[j],t) for j,t in zip(ids,w,strict=True) if t]
            mass = sum(abs(t) for t in w)
            error = sum(abs(z-sum(a[i]*t for a,t in y)/D) for i,z in enumerate(c))
            width = (ball(CAP*F(mass,D))+error)*C*ball(E)
            caps[k] = bounds(width,UNIT)[1]
            debt.append([mass,bounds(error,SCALE_PRICE)[1]])
        return caps,debt

    def evaluate(self,ids,rows):
        widths,debt = self.strips(ids,rows)
        bill = dict(sites=len(ids),widths=widths,debt=debt,passed=False)
        # Both amplitude strips and the same three oriented lines.
        # Only the large circle is needed for the uniform statement.
        mask = sum(1<<k for k in AXES if k<8)
        speed,vertices = radius(widths,mask)
        f = self.f
        W = arb(widths[8]**2+widths[9]**2).sqrt()/UNIT
        try:
            _,test = circle(f.a,f.f,f.u,arb(1)/5,f.a2,f.a3,speed,W)
        except ValueError as exc:
            if str(exc)!="No pair enclosure":
                raise
            return dict(bill,refusal=str(exc))
        q = dict(speed=bounds(speed,UNIT)[1],outer=test["q"])
        b = bounds(self.mass*UNIT/test["margin"],UNIT)[1]
        need(b<10**11,"Large prior")
        V = arb(2*q["speed"])/UNIT
        base = [W/abs(f.a2),V]+self.prior[2:]
        d = [min(h.upper(),(s*W+r*V+e).upper()) for h,(s,r,e)
             in zip(base,self.affine,strict=True)]
        price = terms(q,dict(ratio=b),self.prior,d)
        bill.update(vertices=vertices,prior_ratio=b,margin=test["margin"],q=q,price=price,
                    passed=price["ceiling"]<=TARGET,upper=price["ceiling"])
        return bill


def incumbent():
    t = load("opt263.json")["arms"][0]
    raw = load("gain263.json")["arms"][0]["quotes"]
    ids = t["schedule"]
    def weights(k):
        row = dict(raw[k]["rows"])
        return [row.get(j,0) for j in ids]
    need(t["summary"]["axes"]==list(AXES) and len(ids)==308,"Prior")
    return ids,[weights(k) for k in AXES]


def rank(ids,rows):
    scale = [sum(abs(t) for t in row) or 1 for row in rows]
    return [sum(F(abs(row[k]),mass) for row,mass in zip(rows,scale,strict=True))
            for k in range(len(ids))]
