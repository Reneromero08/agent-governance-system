"""Check each repaired root identity and disprove a stronger vector cost interpretation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh check263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from grade254 import load,check
from grade262 import bound,center,contains,UNIT,A
from flint import arb,ctx
from tilt263 import STEPS,high
from peel227 import lock,need,encoded,mode,digest,save

SRC = ("TILT263.md","check263.py","tilt263.py","tilt263.json","grade263.py","grade263.json",
       "grade261.json","grade262.py","grade254.py","fine263.json","signed263.py",
       "challenge263.json","opt263.json","peel227.py")


def counterexample():
    # Four sensors, one free constant. Same maximum loss with
    # three sensors, but a strictly worse second component.
    sites = [(0,0),(3,-1),(3,1),(1,3)]
    cases = [((3,0),(F(2,3),0,-1),[-1,F(1,2),F(1,2),0],2),
             ((1,1),(F(1,2),F(1,2),-1),[F(-1,2),0,F(1,4),F(1,4)],1),
             ((1,1),(F(1,3),1,-1),[F(-1,3),0,F(1,3)],F(4,3))]
    values = []
    for k,((a,b),(x,y,h),prices,p) in enumerate(cases):
        # A free coordinate bound on y supplies the last 2/3.
        box = F(2,3) if k==2 else 0
        need(sum(prices)==0 and abs(x)<=1 and abs(y)<=1,"Gain or box")
        rows = sites[:len(prices)]
        need(all(abs(i*x+j*y+h)<=1 for i,j in rows),"Primal")
        need(sum(t*i for t,(i,j) in zip(prices,rows,strict=True))==a and
             sum(t*j for t,(i,j) in zip(prices,rows,strict=True))+box==b,"Dual")
        need(sum(map(abs,prices))+box==a*x+b*y==p,"Equality")
        values.append(str(p))
    return values


def verify(history,summary):
    need(tuple(q["step"] for q in history)==STEPS,"Snapshots")
    best = []
    for i in range(32):
        choices = []
        for row in history:
            price,noise,shift,rem = row["prices"][i]
            need(price<=noise+shift+rem<=price+2 and min(noise,rem)>=0,"Upper rounding")
            choices.append((price,row["step"]))
        best.append(min(choices))
    top = max(t[0] for t in best)
    need(top==summary["top"] and [x[1] for x in best]==summary["steps"] and
         summary["price"]==high(arb(top)/(arb.pi()/32).cos()),"Angle")
    return dict(negative=sum(p<0 for p,_ in best),
                distinct=len({k for _,k in best}),worst=top,checks=32*len(history))


def run():
    ctx.prec,ctx.threads = 192,1
    trial,old,ref,base = map(load,("tilt263.json","grade263.json","grade261.json","fine263.json"))
    for t in (trial,old,ref,base):
        check(t["inputs"])
    needed = {(i,j) for i,r in enumerate(base["rows"])
              for j,t in enumerate(r["cases"]) if t["signed"]>1000}
    out = []
    for row in trial["rows"]:
        i,j = row["slot"],row["index"]
        need((i,j) in needed,"Spurious case")
        needed.remove((i,j))
        r = ref["rows"][i]
        prev = old["fine"][i]["hits"][j]
        s = row["summary"]
        need(row["input"]==r["input"] and row["center"]==base["rows"][i]["cases"][j]["center"]
             and s["old"]==prev["signed"],"Binding")
        pts = [t["reference"] for t in r["points"]]
        actual = bound(center(row),pts[prev["root"]])
        checks = {}
        for k in ("unshifted","tilted"):
            data = row[k]
            checks[k] = verify(data["history"],data["summary"])
            need(s[k]==data["summary"]["radius"] and
                 data["summary"]["slack"]>0,"Interior price")
        need(s["chosen"]==min(s[k] for k in ("old","tilted","unshifted")),"Selection")
        for value in s.values():
            need(contains(row,pts,value)==[prev["root"]] and actual<=A*value,"Moved root")
        out.append(dict(level=r["id"],slot=i,root=prev["root"],actual=actual,
                        checks=checks,**s))
    need(not needed,"Missing case")
    policy = old["policies"][1]
    total = policy["located"]+sum(t["chosen"]<=1000 for t in out)
    summary = dict(before=policy["located"],after=total,control=policy["located"]+
                   sum(t["unshifted"]<=1000 for t in out),bits=policy["total_bits"],
                   depth=policy["depth"],new_readings=0,extra_bits=0,
                   smaller=sum(t["tilted"]<t["unshifted"] for t in out),
                   ray_checks=sum(c["checks"] for t in out for c in t["checks"].values()))
    print("Repair",summary,flush=True)
    return dict(rows=out,summary=summary,unit=UNIT,root_unit=UNIT//A,
                vector_counterexample=counterexample())


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SRC}
    save("check263.json",encoded(dict(inputs=src,**run())),write)
