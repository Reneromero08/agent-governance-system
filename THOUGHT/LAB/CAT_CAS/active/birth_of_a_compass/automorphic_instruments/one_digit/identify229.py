"""Choose integer returns by separation after removing the unknown gain and the split pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh identify229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from itertools import combinations,product
import numpy as np
from flint import arb,ctx

from fault229 import ticks
from peel227 import HERE,digest,encoded,mode,need,save

SMALL = ((3,0),(3,2),(3,-2))
CANDIDATES = ((1,1),)+SMALL
MAX = 20


def vectors():
    # Each first harmonic is exactly collinear across the chosen heights.
    data = {}
    for x,y in SMALL:
        n = x*x+y*y
        r = arb(1)/n**3
        h = 12*(arb(y)/x).atan()
        v = [r*((h+2*k*arb.pi()*arb(n).log()/arb(5).log()).cos()-h.cos())
             for k in range(MAX+1)]
        data[(x,y)] = (r,v,arb(2)/99999+2*r*r/(1-r))
    return data


def screen(indices,table,contrast):
    # H_j(d) is the true return for 1+i. Use |log x-log y| >= |x-y|/max(x,y).
    def lower(i,j):
        u,v = contrast[i],contrast[j]
        return arb(520)/6561*16/65*abs(u-v)*u*v/(u+v)
    floor = max(lower(i,j).lower() for i,j in combinations(indices,2))
    if floor<=arb(6)/1000+arb(2)/99999:
        return None
    arms = []
    for key,(r,f,e) in table.items():
        a = [f[i] for i in indices]
        peak = max(abs(v).lower() for v in a)
        # The null channel has only the log-report allowance.
        need(2*peak+e<arb(6)/1000 and 4*r+e<arb(6)/1000,"Gate")
        limits = [(e+arb(2)/99999)/peak]
        for other,(_,g,h) in table.items():
            if other==key:
                continue
            b = [g[i] for i in indices]
            # The other amplitude is completely free. An exterior product cancels it.
            def gap(i,j):
                return abs(a[i]*b[j]-a[j]*b[i])/(abs(b[i])+abs(b[j]))
            sep = max(gap(i,j).lower() for i,j in combinations(range(len(a)),2))
            need(sep>0,"Collinear candidates")
            limits.append((e+h)/sep)
        arms.append(max(x.upper() for x in limits))
    return dict(returns=list(indices),floor=ticks(floor)[0],threshold=ticks(max(arms))[1],
                by_prime=[ticks(x)[1] for x in arms])


def choose():
    table = vectors()
    contrast = [1-(2*k*arb(2).log()/arb(5).log()).cos_pi() for k in range(MAX+1)]
    out = {}
    for size in (2,3):
        accepted = []
        for rest in combinations(range(2,MAX+1),size-1):
            row = screen((1,)+rest,table,contrast)
            if row is not None:
                accepted.append(row)
        accepted.sort(key=lambda x:(x["threshold"],x["returns"]))
        out[str(size)] = dict(eligible=len(accepted),best=accepted[0],next=accepted[1])
    out["first_two"] = screen((1,2),table,contrast)
    return out


def classify(k,delta,minimum):
    # A positive lower bound is an explicit promise for SMALL only.
    # When it is zero retain all feasible answers, including absence.
    if max(abs(delta))>.006:
        return {(1,1)}
    possible = {None} if max(abs(delta))<=2/99999 else set()
    for p in SMALL:
        z = complex(*p)
        r = abs(z)**-6
        b = 12*np.angle(z)
        v = r*(np.cos(b+2*np.pi*k*np.log(abs(z))/np.log(np.sqrt(5)))-np.cos(b))
        radius = 2/99999+2*r*r/(1-r)
        low,high = (delta-radius)/v,(delta+radius)/v
        l = max(-2.,np.minimum(low,high).max())
        h = min(2.,np.maximum(low,high).min())
        if l<=h and (l<=-minimum or h>=minimum):
            possible.add(p)
    return possible


def controls(indices,minimum):
    # Direct quadratic measurements with common gain and both target primes.
    # Include clean data and every +/-10 ppm pattern for every case.
    k = np.array(indices)
    t = 2*np.pi*np.array([0,*indices])/np.log(np.sqrt(5))
    clean = np.zeros(len(t))
    errors = [clean]+[np.log1p(np.array(v)/10**5) for v in product((-1,1),repeat=len(t))]
    count = 0
    for hidden in (None,*CANDIDATES):
        vals = np.linspace(-2,2,41)
        if hidden in SMALL:
            vals = np.append(vals[abs(vals)>minimum],[-minimum,minimum])
        if hidden is None:
            vals = [0]
        for a in vals:
            p = np.array([2+1j,2-1j]+([] if hidden is None else [complex(*hidden)]))
            weights = np.array([.6,-1.7]+([] if hidden is None else [a]))
            z = np.exp(-12j*np.angle(p)-(6+1j*t[:,None])*np.log(abs(p)))
            logs = np.log(4.7/abs((1-weights*z+z*z).prod(1)))
            for e in errors:
                y = logs-e
                need(classify(k,y[1:]-y[0],minimum)=={hidden},"Wrong identity")
                count += 1
    need(len(classify(k,np.zeros(len(k)),0.))==4,"Weak signal falsely excluded")
    return count


def run(write):
    ctx.prec = 192
    ctx.threads = 1
    d = choose()
    tests = {}
    for name,row,m in (("early",d["first_two"],352),("two",d["2"]["best"],233),
                       ("three",d["3"]["best"],81)):
        need(row["threshold"]<m*10**15,"Weak-mode threshold")
        tests[name] = dict(returns=row["returns"],minimum_per_1000=m,
                           cases=controls(row["returns"],m/1000))
        print(name,row,tests[name]["cases"])
    # All other primes in the menu can share a zero residual, even if the
    # free weight is nonzero. This comparison holds for every t at sigma>=6.
    u = arb(1)/(200*729)+arb(1)/729**2
    need(u/(1-u)<arb(1)/100000,"Common report")
    sources = {f:digest((HERE/f).read_bytes()) for f in ("identify229.py","fault229.py")}
    save("identify229.json",encoded(dict(inputs=sources,unit="1e-18",design=d,grid=tests,
                                         silent_upper=ticks(u/(1-u))[1])),write)


if __name__=="__main__":
    run(mode())
