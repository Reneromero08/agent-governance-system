"""Audit complex forecasts against a direct Gaussian expansion with ball arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compare259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import defaultdict,Counter
from fractions import Fraction as F
from random import Random
from flint import arb,acb,ctx

from audit257 import factors,poly
from atlas256 import split
from frame257 import ball
from grade254 import load,check
from peel227 import save,mode,lock,digest,encoded,need

SOURCE = ("compare259.py","phase259.json","tube259.py","phase259.py","audit257.py",
          "bridge256.py","atlas256.py","frame257.py","sealed259.json","PHASEPLAN259.md")
OUTPUT = 10**15


def worlds():
    def free(seed):
        rng = Random(seed)
        z = {(1,1):F(3,5)}
        for p,(a,b) in split().items():
            z[a,b] = F(rng.randrange(-6,7),5)
            z[a,-b] = F(rng.randrange(-6,7),5)
        return z|{(2,1):F(7,5),(2,-1):F(3,5)}
    main = free(259001)
    flip = {(a,b if a==b else -b):x for (a,b),x in main.items()}
    out = [main,flip,free(259002)|{(2,1):F(1,10),(2,-1):F(-1,10)}]
    for i in (-1,1):
        x = F(25010+i,20000)
        out.append(main|{(2,1):x,(2,-1):-x,(1,1):F(2*i)})
    for i in (-1,1):
        w = main|{(2,1):F(2),(2,-1):F(-2),(1,1):F(2*i)}
        for p in (4001,4481):
            a,b = split()[p]
            w[a,b],w[a,-b] = F(i*30001,2000000),F(-i*30001,2000000)
        out.append(w)
    return out


def product(w,atoms):
    c = defaultdict(F)
    for n,s,f in atoms:
        for key,k in f:
            if key[1]==0:
                x = F(2,3)
            else:
                x = w[key]
            s *= poly(x,k)
        c[n] += s
    return dict(c)


def inputs():
    atoms = factors()
    ws = worlds()
    data = [product(w,atoms) for w in ws]
    need(all(data[0][n]==-data[1][n] for n in data[0]),"Global sign")
    twin = ws[0].copy()
    changed = 0
    for p,(a,b) in split().items():
        if p*5>4624:
            for h in (b,-b):
                twin[a,h] += F(1,2)
                need(abs(twin[a,h])<=2,"Shift feasibility")
            changed += 1
    need(changed==233 and product(twin,atoms)==data[0],"Even complex coordinates collide")
    return [(ball(F(n,5)).log()/2,[ball(c[n]/c[5]) for c in data]) for n in sorted(data[0])]


def exact(grid,s,t):
    waves = [acb(0) for i in range(7)]
    for x,row in grid:
        z = (-acb(ball(s),ball(t))*x).exp()
        for i,v in enumerate(row):
            waves[i] += v*z
    return waves


def ceil(x):
    return int((x*OUTPUT).upper().ceil().unique_fmpz())


def run():
    ctx.prec,ctx.threads = 144,1
    a = load("phase259.json")
    check(a["inputs"])
    ticks = a["ticks"]
    envelope = a["envelope"]
    grid = inputs()
    table = {}
    totals = defaultdict(Counter)
    misses = []
    first = {}
    limit = arb(3)/100
    for tag,row in a["answers"].items():
        seen = {}
        for sigma,time,i,x,y,yes,phase in row["records"]:
            key = F(sigma),F(time)
            if key not in table:
                table[key] = exact(grid,*key)
            truth = table[key][i]
            z = acb(x,y)/ticks
            error = abs(z-truth)
            need(abs(z)>0 and abs(truth)>0,"Undefined phase")
            radians = abs((z*truth.conjugate()).arg())
            r = envelope["rows"][sigma]
            upper = arb(r["error"])/envelope["unit"]+arb(1)/ticks
            need(yes==bool(upper<=limit) and phase==bool(upper<abs(z)*limit.sin()),"Policy")
            count = totals[sigma]
            count["graded"] += 1
            count["complex"] += int(yes)
            count["phase"] += int(phase)
            count["over_disk"] += int(not error<=upper)
            for k,v,flag in (("complex",error,yes),("phase",radians,phase)):
                count[k+"_worst"] = max(count[k+"_worst"],ceil(v))
                count[k+"_actual"] += int(v<=limit)
                if flag and not v<=limit:
                    misses.append([tag,sigma,time,i,k,ceil(v)])
                if not flag:
                    first.setdefault(k+sigma,[tag,time,i,x,y,ceil(v)])
            seen[key,i] = x,y
        need(len(seen)==567,"Incomplete panel")
        for ((s,t),i),(x,y) in seen.items():
            need(seen[(s,-t),i]==(x,-y) and (i or seen[(s,t),1]==(x,y)),"Conjugation")
    need(len(table)==81 and len(a["answers"])==5,"Coverage")
    print("misses",len(misses),"global sign flip and 233 common shifts verified")
    for s,c in totals.items():
        print(s,c["complex"],c["phase"],c["complex_worst"]/OUTPUT,
              c["phase_worst"]/OUTPUT,c["over_disk"])
    return dict(unit=OUTPUT,rows={s:dict(v) for s,v in totals.items()},misses=misses,
                global_sign=True,same_complex=233,abstention_examples=first)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("compare259.json",encoded(dict(inputs=src,**run())),write)
