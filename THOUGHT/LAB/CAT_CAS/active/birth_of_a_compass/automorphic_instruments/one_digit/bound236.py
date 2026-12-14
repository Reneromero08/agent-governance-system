"""Bound mixed Gaussian prime contrasts from a single angular pair.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from flint import acb,arb,ctx
from bound235 import load,pins
from instrument233 import split,H,ALICE
from height231 import above
from read235 import UNIT
from peel227 import lock,mode,save,need,encoded,digest

# Absolute angular indices and heights in thousandths. No fitted data.
CANDIDATES = ((105,363700),(62,292735),(33,292735),(6,128625),
              (138,128630),(141,128760),(50,388095),(109,126880))
X,Y = (2,1),(3,2)
SRC = ("bound235.json","bound235.py","read235.py","instrument233.py",
       "instrument233.json","bound232.py","height231.py","peel227.py")


def projection(m,t,p,k):
    z = acb(*p)
    return (4*m*k*z.arg()).sin()*(abs(z).log()*k*t/1000).sin()*abs(z)**(-6*k)


def tick(x):
    return int((x*UNIT+arb(1)/2).floor().unique_fmpz())


def design(m,t):
    q = tick(1/projection(m,t,Y,1))
    w = arb(q)/UNIT
    c = tick(w*projection(m,t,X,1))
    target = {X:arb(c)/UNIT,Y:arb(1)}
    leak = high = tail = arb(0)
    for p in split(H):
        r = abs(acb(*p))**-6
        n = 5 if p[0]<=8 else 1
        leak += 4*abs(w*projection(m,t,p,1)-target.get(p,0))
        for k in range(2,n+1):
            high += 4*abs(w*projection(m,t,p,k))/k
        tail += 4*r**(n+1)/((n+1)*(1-r))
    outer = 1/(arb(H)**4*(1-arb(H+1)**-6))
    costs = list(map(above,[abs(w)/99999,leak,high,abs(w)*tail,abs(w)*outer]))
    cap = (sum(costs)+999999)//10**6+1
    need(0<cap<UNIT and c!=0,"Degenerate query")
    return dict(m=m,t=t,c=c,q=q,costs=costs,cap=cap)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {p:digest(lock(p)) for p in SRC}
    src.update(pins("bound236.py"))
    avoid = set(ALICE)
    for r in load("bound235.json")["readers"]:
        avoid.update([r["x"]["high"]["m"],*r["ms"]])
    avoid.update(abs(m) for d in load("instrument233.json")["bob"][6:] for m,w in d["row"])
    options = []
    for m,t in CANDIDATES:
        need(0<m<=158 and m not in avoid,"Reused angle")
        avoid.add(m)
        d = design(m,t)
        options.append(d)
        print(m,t,d["c"]/UNIT,d["cap"]/UNIT)
    save("bound236.json",encoded(dict(inputs=src,scale=UNIT,cost_scale=10**18,
                                       options=options)),write)


if __name__=="__main__":
    run(mode())
