"""Widen the product and sensor class after grading, keeping all previous decisions on record.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh robust260.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a finite wave zero count from bounded log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves a count of zeros on a selected contour
"""

from fractions import Fraction as F
from math import ceil
from flint import arb,ctx
import numpy as np
from frame257 import ball
from posterior260 import PRICE,E,U,NS
from thin258 import ODD,MAX
from grade254 import load
from contour260 import series,contour,circle,high
from local260 import retry
from truth260 import path,exact
from peel227 import need,save,encoded,mode,digest,lock

SOURCE = ("robust260.py","truth260.py","truth260.json","contour260.py","local260.py",
          "contour260.json","posterior260.json","tight260.py","tight260.json",
          "posterior260.py","thin258.json","thin258.py","frame257.py")
# Post-grade allowances. A conditional class, chosen for this retrospective audit.
EXTRA = F(4,10**15)
SENSOR = E*F(101,100)
EFFECTIVE = SENSOR+EXTRA/F(61,100)


def prices(rate,rows,d):
    # No access to numerical coefficient tables or reference outcomes here.
    ctx.prec,ctx.threads = 192,1
    direct = high(PRICE*ball(EXTRA)*(arb(MAX)/5)**(arb(13)/4))
    shared = ceil(rate["projection"]*EFFECTIVE/E)
    out = []
    for i,(row,p) in enumerate(zip(rows,series(rows),strict=True)):
        t = F(row["projected"],U)
        beta = EFFECTIVE+t/(1-F(d["rate"]))
        dynamics = ceil(PRICE*beta*F(rate["dynamics"]))
        residual = ceil(PRICE*t*F(rate["residual"]))
        r = direct+shared+dynamics+residual
        a = contour(p,r)
        b = retry(p,r) if a["count"] is None else None
        c = circle(p,r)
        out.append(dict(index=i,radius=r,rectangle=a,local=b,disk=c,input=row["input"]))
    return out,shared,direct


def audit(out):
    ref = load("truth260.json")
    need(path().is_file() and digest(path().read_bytes())==ref["archive"],"Reference")
    data = np.fromfile(path(),dtype="<f8").reshape(76,-1)
    base = load("contour260.json")
    guard = ref["guard"]
    for rec,t,v,a in zip(out,ref["rows"],data,base["rows"],strict=True):
        need(rec["input"]==t["input"]==a["input"],"Binding")
        q = dict(zip(NS,exact(v),strict=True))
        miss = [q[m<<k]-q[m]*q[5<<k] for m in ODD
                for k in range(1,9) if m<<k<=MAX]
        miss.append(q[2560]-q[80]*(q[160]-q[40]/128))
        need(len(miss)==647,"Mixed support")
        defect = sum(map(abs,miss))
        signal = F(max(abs(t["hi"]),abs(t["lo"]))+guard,ref["log_scale"])
        rec["member"] = defect<=EXTRA and signal<=SENSOR and not t["outside"]
        rec["defect"] = ceil(defect*10**21)
        rec["noise"] = ceil(signal*10**21)
        rec["same_disk"] = all(rec["disk"].get(k)==a["disk"].get(k)
                               for k in ("center","radius","count"))


def run():
    tight = load("tight260.json")
    d = load("thin258.json")["design"]
    out,shared,direct = prices(tight["rate"],load("posterior260.json")["rows"],d)
    audit(out)
    print("Stress",min(r["radius"] for r in out)/PRICE,max(r["radius"] for r in out)/PRICE)
    print("Members",sum(r["member"] for r in out),"original disk",sum(r["same_disk"] for r in out),
          "local retries",[(r["index"],r["local"]["count"]) for r in out if r["local"]])
    return dict(rows=out,scale=PRICE,quotient=str(EFFECTIVE/E),shared=shared,direct=direct,
                deviation=str(EXTRA),sensor=str(SENSOR),audit_unit=10**21)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("robust260.json",encoded(dict(inputs=src,**run())),write)
