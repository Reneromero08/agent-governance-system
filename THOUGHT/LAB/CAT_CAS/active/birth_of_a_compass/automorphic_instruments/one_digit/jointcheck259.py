"""Cross-check the half-plane bound with integer fourth roots, monotone drops and a sine chord.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh jointcheck259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from math import factorial,isqrt,ceil
from flint import ctx
from thin258 import caps,norms,BASE,H
from grade254 import load
from peel227 import encoded,digest,lock,mode,save,need

SOURCE = ("jointcheck259.py","joint259.json","thin258.json","thin258.py",
          "phase259.json","compare259.json","JOINTPLAN259.md")
UNIT = 10**18
SCALE = 10**30


def charges(coords):
    odd,two = caps()
    result = dict.fromkeys(coords,F(0))
    # Round each amplification upward to an integer using fourth roots.
    for n in norms()[1:]:
        z = n**13//5**13
        k = 1+isqrt(isqrt(z))
        need((k-1)**4<=z<k**4,"Fourth root")
        if n in result:
            result[n] += k
        elif n==2560:
            result[80] += k*(two[32]+two[8]/128)
            result[40] += k*two[16]/128
            result[160] += k*two[16]
        else:
            r = n&-n
            m = n//r
            result[m] += k*two[r]
            result[5*r] += k*odd[F(m,5)]
    return [ceil(result[n]) for n in coords]


def alternate():
    ctx.prec,ctx.threads = 192,1
    d = load("thin258.json")["design"]
    m,L,n = d["norms"],d["L"],d["sites"]
    a = charges(m)
    epoch = d["certificate"]
    reserve = sum(x*(u-v) for x,u,v in zip(a,epoch,d["noise"],strict=True))
    need(min(epoch)>0 and all(u>=v for u,v in zip(epoch,d["noise"])),"Component envelope")
    # omega in (.30, .435*6.84) by a log series and a Taylor lower bound.
    need(m==sorted(m) and m[0]==10 and m[-1]<=4624 and H==F(87,100),"Range")
    need(2*(F(1,3)+F(1,81))*H/2>F(3,10) and
         sum(F(684,100)**j/factorial(j) for j in range(32))>925 and
         2*F(314,100)-H*F(684,100)>F(3,10),"Sum phase separation")
    slopes = [u*(2*n-u) for u in L]
    sides = [min(u,2*n-u) for u in L]
    def cap(v,q):
        return (v*SCALE+q-1)//q
    mean = sum(2*x*cap(220**2,21**2*b) for x,b in zip(a,slopes,strict=True))
    both = 0
    for i,p in enumerate(m):
        for j in range(i+1):
            # Positive drops of a product of trapezoids increase at the
            # two corners then decrease. Their maximum is at the last corner.
            peak = 2*min(sides[i],sides[j])-1
            den = slopes[i]*slopes[j]
            direct = cap(1,2*n-min(sides[i],sides[j]))
            plus = min(direct,cap(peak*220**2,den*21**2))
            minus = direct if i==j else min(direct,cap(peak*(22*200*p)**2,
                     den*(7*87*(p-m[j]))**2))
            both += (1 if i==j else 2)*a[i]*a[j]*(plus+minus)
    # The half in cos*cos cancels half of the factor four spent on the row.
    projected = 1+isqrt(2*(2*n-1)*both*SCALE)
    e = BASE/2**27
    result = e*(F(reserve,10**6)+F(mean+projected,SCALE))
    print("Integer upper",float(result),flush=True)
    need(result<F(3,100),"Independent disk")
    return ceil(result*UNIT)


def run():
    extra = alternate()
    joint = load("joint259.json")
    phase = load("phase259.json")
    previous = load("compare259.json")
    need(joint["passed"] and joint["depth"]==27 and joint["unit"]==UNIT,"Initial release")
    need(all(r["complex_actual"]==r["phase_actual"]==r["graded"] for r in
             previous["rows"].values()),"Lookback grading")
    # A retrospective release using only the frozen predictions and public bounds.
    t = phase["ticks"]
    stats = {}
    for key in ("1/2","1"):
        eps = F(joint["rows"][key]["joint"],UNIT)+F(1,t)
        ok = 0
        total = 0
        sine = F(3,100)-F(3,100)**3/6
        for group in phase["answers"].values():
            for s,_,i,x,y,_,_ in group["records"]:
                if s==key:
                    total += 1
                    ok += int((x*x+y*y)*sine**2>(eps*t)**2)
        need(eps<F(3,100) and total==315,"Panel")
        stats[key] = dict(angles=ok,values=total)
    print(stats)
    return dict(unit=UNIT,independent=extra,retrospective=stats)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("jointcheck259.json",encoded(dict(inputs=src,**run())),write)
