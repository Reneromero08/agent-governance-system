"""Fit only coarse archive readings and the original common column.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pilot262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from pathlib import Path
from math import ceil
import os
from flint import ctx
import numpy as np

from grade254 import load
from posterior260 import E,N,U,Z,PRICE,proposal,lift,charges
from prices261 import axis_caps,design,rates,GAMMA,DEFECT
from peel227 import need,lock,digest,mode,encoded,save

SRC = ("PLAN262.md","pack262.py","pack262.json","pilot262.py","posterior260.py",
       "prices261.py","thin258.py","thin258.json","major259.py","tight260.py",
       "joint259.py","observer259.py","observer258.py","grade254.py","peel227.py")
CAP = 7200000000


def charge(record,d,rate,scale):
    raw,pr = record
    t = F(ceil(pr*U),U)
    eta = scale*E*F(101,100)+DEFECT/F(61,100)
    gamma = eta+t/(1-F(d["rate"]))
    a,b = gamma*F(rate["dynamics"]),t*F(rate["residual"])
    joint = ceil(rate["projection"]*eta/E)+ceil(PRICE*a)+ceil(PRICE*b)
    # The joint allowance and coordinate scale travel together.
    # A failed prior cap is visible, never clipped down to pass.
    multiplier = max(100*scale,ceil(100*gamma/GAMMA),ceil(100*joint/CAP))
    need(100*gamma<=multiplier*GAMMA and 100*joint<=multiplier*CAP,"Scale")
    return dict(raw=ceil(raw*U),projected=ceil(t*U),joint=joint,gamma=str(gamma),
                scale100=multiplier,over=multiplier!=100*scale)


def read(name,k):
    path = Path(os.environ["TMPDIR"])/name
    need(path.is_file() and not path.is_symlink(),"Missing channel "+name)
    a = np.fromfile(path,dtype="<i8")
    return a.reshape(N,k)


def run():
    packed = load("pack262.json")
    a = read("pilot262.i8",76)
    single = read("common261.i8",1)
    need(digest(a.tobytes())==packed["coarse"] and not np.any(a%packed["width"]),"Pilot")
    # The common column has no construction or true coordinates attached.
    arr = np.concatenate([a,single],axis=1)
    before = digest(arr.tobytes())
    d = load("thin258.json")["design"]
    grid = proposal(d,arr)
    ctx.prec,ctx.threads = 192,1
    costs = charges(arr,[lift(row) for row in grid],Z,d)
    need(digest(arr.tobytes())==before,"Restore input")
    h,v = design()
    rate = rates(h,v)
    axis = axis_caps(v)
    need(sum(axis)>CAP,"Joint budget")
    rows = [dict(input=digest(col.tobytes()),x=b,depth=24 if i<76 else 27,
                 **charge(score,d,rate,8 if i<76 else 1))
            for i,(col,b,score) in enumerate(zip(arr.T,grid,costs,strict=True))]
    need(len({r["input"] for r in rows})==77,"Key collision")
    print("Fitted",len(rows),"over",sum(r["over"] for r in rows),
          "maximum multiplier",max(r["scale100"] for r in rows),flush=True)
    return dict(before=before,restored=True,rows=rows,rate=rate,axis=axis,
                sites=N,price=PRICE,error_unit=U,fine_cap=CAP)


if __name__=="__main__":
    write = mode()
    src = {n:digest(lock(n)) for n in SRC}
    save("pilot262.json",encoded(dict(inputs=src,**run())),write)
