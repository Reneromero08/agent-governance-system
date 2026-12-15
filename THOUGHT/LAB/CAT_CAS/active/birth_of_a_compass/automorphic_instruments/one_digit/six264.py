"""Rebuild the full witness bank column by column and try to fool the six visits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh six264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import numpy as np
from wall264 import Frame,GRID,bank,certify,guards,direct,SRC as BASE
from grade254 import load,check
from peel227 import lock,digest,encoded,need,mode,save

SRC = BASE+("challenge263.json","wall264.json","tree264.json","reuse264.json",
            "counter264.py","counter264.json","SIX264.md","six264.py")


def no_five(edges):
    # A bit position is a TIME, in contrast to the previous
    # encoding by constraint. Explicitly try every next time.
    rows = tuple(sorted({sum(1<<j for j in r) for r in edges},key=lambda x:(x.bit_count(),x)))
    failed = set()
    def possible(pending,n):
        if not pending:
            return True
        if (pending,n) in failed:
            return False
        first,*rest = pending
        if n==1:
            # A single further hit must belong to their intersection.
            for s in rest:
                first &= s
                if not first:
                    break
            if first:
                return True
        else:
            while first:
                j = first & -first
                first ^= j
                if possible(tuple(r for r in rest if not r&j),n-1):
                    return True
        need(len(failed)<200000,"Independent cap")
        failed.add((pending,n))
        return False
    ruled_out = not possible(rows,5)
    return dict(unique=len(rows),states=len(failed),ruled_out=ruled_out)


def run():
    u,t,w,a,c = [load(k+"264.json") for k in ("reuse","tree","wall","attacks","counter")]
    for z in (u,t,w,a,c):
        check(z["inputs"])
    ids = c["ids"]
    need(ids==u["summary"]["answer"] and len(set(ids))==6,"Six")
    f = Frame()
    mat = bank(f)
    need(guards()==w["charges"] and digest(mat.astype("<i8").tobytes())==w["integer_bank"],
         "Guard")
    masks,records = [],[]
    def observe(q,mask_hash):
        *v,h = q["point"]
        need(len(v)==139 and all(type(x)==int for x in [*v,h]) and abs(h)<=143*GRID and
             max(map(abs,v))<=GRID,"Box")
        y = np.full(len(mat),h*GRID,dtype=np.int64)
        for x,row in zip(v,mat.T,strict=True):
            y += row*x
        sites = np.nonzero(GRID**2-np.abs(y)<GRID**2//100000)[0].tolist()
        need(digest(encoded(sites))==mask_hash,"Rebuilt mask")
        masks.append(sites)
        records.append(direct(f,v))
    for r,ref in zip(a["pack"]["proposals"],w["groups"],strict=True):
        observe(r,digest(encoded(ref["exception"])))
    for row in u["records"]:
        q = t["trace"][row["node"]]["witness"]
        observe(q,row["mask"])
    need(len(masks)==246,"Original bank")
    s = no_five(masks)
    s["hit"] = all(set(ids).intersection(r) for r in masks)
    s["direct"] = sum(int(r["pass_direct"]) for r in records)
    s["minimum"] = min((r["lower"] for r in records if r["pass_direct"]),default=None)
    s["confirmed"] = s["direct"]==246 and s["ruled_out"] and s["hit"]
    # The new control enters only after all 246 old pairs.
    challenge = None
    if c["candidate"] is not None:
        challenge = certify(f,mat,c["candidate"],True)
        need(set(ids).isdisjoint(challenge["exception"]),"Outside six")
        s["counter"] = challenge["direct"].get("lower")
        s["defeated"] = challenge["passed"] and challenge["direct"]["pass_direct"]
    print("Independent set verification",s,flush=True)
    return dict(summary=s,ids=ids,direct=records,challenge=challenge)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("six264.json",encoded(dict(inputs=src,**run())),write)
