"""Estimate break-even intervals from previously paid development trajectories and carry them through a catalytic packet.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how long a calibration takes to pay for itself and transfer that estimate to a different budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite horizon selection among measured learning procedures
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREV = HERE.parent/"revising_the_learning_schedule"
sys.path.insert(0,str(PREV))
from records import ANCESTOR,LEARN,check,read,ident,digest,parcel,open_record,LIMIT,pack
from plans import DURATIONS,unpack,duration

TRAIN = "978b4bd2e5e349cdca8f2588c7d585af38e43a633572512f9c0455e7c73d9214"
MODEL = "568f8aa7e95e3cf84bdda9d8134c49782190eae5f28c51b90c907bfe8ba778fe"
KIND = "compass.service_lifetime.v1"
TEST = "compass.cost_curve_transfer.v1"
BUDGET = (512,4096,12288,32768,131072)
END = BUDGET[-1]
COSTS = [duration(i) for i in range(9)]+[0]
ORDER = sorted(range(10),key=lambda i:(COSTS[i],i))


def save(name,mode,value,kind=None):
    raw = parcel(kind,value,kind) if kind else pack(value)+b"\n"
    path = HERE/name
    check(mode in ("record","check"),"Bad request")
    if mode=="record" and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Mismatched "+name)
    pin = digest(raw)
    print(name,pin,len(raw),flush=True)
    return pin


def restore(name,pin,kind):
    raw = (HERE/name).read_bytes()
    body = open_record(raw,pin,kind)
    check(parcel(kind,body,kind)==raw,"Failed restoration")
    return body


def history():
    paid = read("experience.holo",TRAIN,LEARN)
    data = paid["data"]
    check(paid["ancestor"]==ANCESTOR and len(data["initial"])==16 and
          data["selection"]["diagnosis"]["tests"]==[[i,0,"policy"] for i in range(8)],
          "Unknown portfolio")
    seen = np.zeros((10,LIMIT),dtype=np.int64)
    for a,b in zip(data["initial"],data["more"],strict=True):
        for j,r in enumerate(b+a):
            log = np.frombuffer(unpack(r["log"]),dtype=np.uint8)&1
            check(len(log)==LIMIT and int(log.sum())==r["hits"],"Unpaid prefix")
            seen[j] += log
    return seen.cumsum(axis=1),paid["reader"],sum(z["charged"] for bill in paid["bills"][:2] for z in bill)


def law(cumulative,tail):
    # Scores in units of one over tail. No rounding at a break-even point.
    observed = cumulative*tail
    slope = cumulative[:,-1]-cumulative[:,-1-tail]
    future = observed[:,-1:]+slope[:,None]*np.arange(1,END-LIMIT+1)
    curves = np.hstack([observed,future])
    choices = np.asarray(ORDER)[np.argmax(curves[ORDER],axis=0)]
    start = np.r_[0,1+np.flatnonzero(np.diff(choices))]
    boundaries = np.r_[start,END].tolist()
    intervals = [[a+1,b,int(choices[a])] for a,b in zip(boundaries,boundaries[1:])]
    offers = [dict(h=h,chosen=int(choices[h-1]),scores=curves[:,h-1].tolist()) for h in BUDGET]
    return dict(tail=tail,slopes=slope.tolist(),observed=cumulative[:,-1].tolist(),
                intervals=intervals,offers=offers)


def decide(rule,horizon):
    check(0<horizon<=END,"Unknown horizon")
    applicable = [i for lo,hi,i in rule["intervals"] if lo<=horizon<=hi]
    check(len(applicable)==1,"Coverage failure")
    return applicable[0]


def estimate():
    data,reader,bill = history()
    rules = [law(data,n) for n in (8192,2048,4096)]
    return dict(experience=TRAIN,model=MODEL,reader=reader,bill=bill,
                rules=rules,curves=ident(data.tolist()),durations=COSTS,order=ORDER,
                sources={name:digest((HERE/name).read_bytes()) for name in ("PROTOCOL.md","lifetime.py")})


if __name__=="__main__":
    proposal = estimate()
    for r in proposal["rules"]:
        print(r["tail"],[decide(r,h) for h in BUDGET],len(r["intervals"]),r["intervals"][-4:])
    pin = save("prices.holo",sys.argv[1],proposal,KIND)
    check(restore("prices.holo",pin,KIND)==proposal,"Price drift")
