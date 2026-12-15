"""Check exact time exceptions and both complex midpoints independently.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import os
from pathlib import Path
import numpy as np
from grade254 import load,check
from wall264 import Frame,bank,guards,certify,SAFE,GRID,SRC as BASE
from double261 import N
from peel227 import lock,need,digest,mode,save,encoded

SRC = BASE+("PLAN265.md","judge265.py","compact265.py","compact265.json","wall264.json",
            "challenge263.json","reuse264.json","counter264.json","six264.json")


def integer(f):
    old = load("wall264.json")
    check(old["inputs"])
    path = Path(os.environ["TMPDIR"])/"rows265.i8"
    if not path.exists():
        A = bank(f)
        with path.open("xb") as s:
            s.write(A.astype("<i8").tobytes())
    raw = path.read_bytes()
    need(not path.is_symlink() and digest(raw)==old["integer_bank"] and
         guards()==old["charges"],"Common integer row proof")
    return np.frombuffer(raw,dtype="<i8").reshape(N,139)


def mask(A,v):
    need(len(v)==140 and all(type(x)==int for x in v) and max(map(abs,v[:-1]))<=GRID
         and abs(v[-1])<=143*GRID,"Domain")
    hits = np.abs(A@np.asarray(v[:-1],dtype=np.int64)+GRID*v[-1])
    return np.flatnonzero(hits>SAFE).tolist()


def evaluate(f,A,q):
    sites = mask(A,q["point"])
    r = certify(f,A,dict(q,exception=sites),True)
    need(r.pop("exception")==sites,"Mask")
    ok = r["passed"] and r["direct"]["pass_direct"]
    need(bool(sites) or not ok,"Empty obstruction")
    return sites,dict(ok=ok,size=len(sites),mask=digest(encoded(sites)),**r)


def old_masks(A):
    old = load("reuse264.json")
    src = load("tree264.json")["trace"]
    checks = load("six264.json")
    need(checks["summary"]["confirmed"],"Old proof")
    rows = []
    for r,ok in zip(load("attacks264.json")["pack"]["proposals"],load("wall264.json")["groups"],strict=True):
        s = mask(A,r["point"])
        need(ok["passed"] and s==ok["exception"],"Earlier mask")
        rows.append(s)
    for t in old["records"]:
        s = mask(A,src[t["node"]]["witness"]["point"])
        need(t["passed"] and digest(encoded(s))==t["mask"],"Tree")
        rows.append(s)
    need(len(rows)==246 and len(set(map(tuple,rows)))==160,"Binding")
    return rows


def run():
    t = load("compact265.json")
    check(t["inputs"])
    f = Frame()
    A = integer(f)
    before = digest(A.tobytes())
    old_masks(A)
    valid,sites = {},{}
    by_vector = {}
    for i,r in enumerate(t["trials"]):
        need(i==r["i"],"Identity")
        if "q" not in r:
            continue
        key = tuple(r["q"]["point"])
        if key not in by_vector:
            by_vector[key] = evaluate(f,A,r["q"])
        sites[i],valid[i] = by_vector[key]
    six = set(load("reuse264.json")["summary"]["answer"])
    seen = {}
    for rule,chosen in t["six"].items():
        if chosen is None:
            seen[rule] = None
        else:
            _,i = chosen
            need(six.isdisjoint(sites[i]),"Path")
            seen[rule] = dict(i=i,safe=N-len(sites[i]),count=len(sites[i]),
                              lower=valid[i]["direct"].get("lower"),ok=valid[i]["ok"])
    arms = []
    for arm in t["arms"]:
        merged,labels = set(),[]
        for r in arm["trace"]:
            i = r["id"]
            if valid[i]["ok"]:
                need(merged.isdisjoint(sites[i]),"Different direct partition")
                merged.update(sites[i])
                labels.append(i)
        arms.append(dict(rank=arm["rank"],enriched=arm["enriched"],indices=labels,
                         sizes=[len(sites[j]) for j in labels],depth=len(labels)))
    n = [a["depth"] for a in arms]
    summary = dict(old_control=len(load("six264.json")["challenge"]["exception"]),
                   six=seen,arms=n,best=max(n),five=max(n)>=5,price_gain=n[3]>n[1],
                   energy_gain=n[1]>n[0] or n[3]>n[2],attempted=len(valid),unique=len(by_vector),
                   accepted=sum(q["ok"] for q in valid.values()))
    print("Disjoint proofs",summary,flush=True)
    need(before==digest(A.tobytes()),"Restored")
    return dict(summary=summary,arms=arms,proofs=valid,bank=before)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("judge265.json",encoded(dict(inputs=src,**run())),write)
