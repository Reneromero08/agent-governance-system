"""Compare committed lattice forecasts against direct local character values with outward enclosures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

import json
import subprocess
from hashlib import sha256

from flint import arb,acb,arb_mat,ctx
from angular229 import DESIGNS,STEPS,TICKS,N
from budget229 import basis
from peel227 import HERE,digest,encoded,lock,mode,need,save

UNIT = 10**15


def up(v):
    return int((v*UNIT).upper().ceil().unique_fmpz())


def target(seed,j):
    raw = sha256(bytes.fromhex(seed)+j.to_bytes(1,"big")).hexdigest()
    tau = arb(int(raw[:4],16)%4096+1)/32
    omega = 4*j+4
    def one(u,v):
        p = acb(u,v)
        return 2*(omega*p.arg()+tau*abs(p).log()).cos()
    return [one(1,1),one(2,1),one(2,-1)]


def clip(x):
    if x>2:
        return arb(2)
    if x<-2:
        return arb(-2)
    need(abs(x)<2,"Ambiguous projection")
    return x


def audit(logs,delta,ops):
    # Evaluate from scratch with real log quadratics, projecting after each update.
    L,z = ops
    k,n = L.nrows(),L.ncols()
    measured = [arb(a)/TICKS-(1+delta[j]).log() for j,a in enumerate(logs[:n])]
    x = [arb(0)]*k
    for _ in range(STEPS):
        rows = []
        for j in range(n):
            y = measured[j]
            for i in range(k):
                u,v = z[i][j].real,z[i][j].imag
                sq = (1-x[i]*u+u*u-v*v)**2+(2*u-x[i])**2*v*v
                y += sq.log()/2+u*x[i]
            rows.append([y])
        x = [clip(t) for t in (L*arb_mat(rows)).entries()]
    return x[:3]


def run(write):
    ctx.prec = 192
    ctx.threads = 1
    keep = ("readings229.json","forecast229.json","budget229.json","lattice229.py",
            "angular229.py","budget229.py","ANGULAR_PLAN229.md")
    src = {n:digest(lock(n)) for n in keep}
    src["grade229.py"] = digest((HERE/"grade229.py").read_bytes())
    read,fore,budget = [json.loads(lock(n)) for n in keep[:3]]
    for f in (read,fore,budget):
        need(all(src[n]==h for n,h in f["inputs"].items()),"Stale input")
    need(read["scale"]==TICKS and len(read["rows"])==len(fore["rows"])==N,"Panel")
    if write:
        release = subprocess.check_output(["git","log","--diff-filter=A","--format=%H","-1",
                                           "--","ANGULAR_PLAN229.md"],cwd=HERE,text=True).strip()
        need(release==read["seed"],"Seed drift")
    bases = {k:basis(*DESIGNS[k]) for k in ("return","eight")}
    steps = {"return":0,"eight":0,"eight_plus":1,"eight_minus":-1}
    rows,grades = [],{key:[] for key in steps}
    slack = arb(3)/10**7
    stress = arb(95)/10**7
    need(slack.exp()*(1+stress)-1<arb(1)/100000 and
         1-(-slack).exp()*(1-stress)<arb(1)/100000,"Noise accounting")
    mismatch = arb(0)
    for j,(logs,r) in enumerate(zip(read["rows"],fore["rows"],strict=True)):
        need(set(r)==set(steps) and len(logs)==8,"Changed arms")
        t = target(read["seed"],j)
        refs = [int((x.mid()*UNIT+arb(1)/2).floor().unique_fmpz()) for x in t]
        need(all(abs(x*UNIT-y)<1 for x,y in zip(t,refs,strict=True)),"Truth rounding")
        rows.append(refs)
        for k,sign in steps.items():
            arm = k.split("_")[0]
            L,z = bases[arm]
            pattern = budget["cases"][arm]["direction"]
            need(all(s*L[1,i]>0 for i,s in enumerate(pattern)),"Bias pattern")
            pred = audit(logs,[a*sign*stress for a in pattern],(L,z))
            for i,(x,y,v) in enumerate(zip(t,r[k],pred,strict=True)):
                mismatch = max(mismatch,abs(v-arb(y)).upper())
                e = abs(arb(y)-x)
                need(abs(e-arb(3)/100)>0,"Threshold straddled")
                grades[k].append((up(e),j,i))
    need(mismatch<arb("1e-10"),"Implementation drift")
    result = {}
    for k,errors in grades.items():
        peak,j,i = max(errors)
        bad = [list(x) for x in errors if x[0]>3*UNIT//100]
        result[k] = dict(peak=peak,at=[j,i],misses=bad,count=len(errors))
        print(k,peak,j,i,len(bad),"misses")
        if k!="return":
            need(not bad and peak<budget["cases"]["eight"]["peak"]*1000+10**5,"Budget")
    need(result["return"]["misses"],"Unexpected transfer")
    print("Max decimal deviation",up(mismatch))
    out = dict(inputs=src,unit="1e-15",centers=rows,radius=1,results=result,drift=up(mismatch))
    save("grade229.json",encoded(out),write)


if __name__=="__main__":
    run(mode())
