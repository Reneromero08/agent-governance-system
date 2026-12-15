"""Retain four-way paired comparisons on new seeds, both sides of the small-row cutoff.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare full solver work on eight held-out jobs against revision 2 and the prior shared workspace
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_confirm.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
from collections import Counter
import json
from pathlib import Path
import resource
from statistics import median
from time import perf_counter_ns as now

import basis_search as search
from basis_search import z,phase,native,read,digest,require,HERE,op,WINNER,build

SEED=0x4b432000
CASES=((22,150,675,True),(24,367,1182,True),(29,368,1216,True),(40,380,1320,True),
       (22,411,32,False),(24,442,1907,True),(29,513,2946,True),(22,520,3200,True))


def schedule():
    best=search.choice()["by_format"]
    names=["r2",WINNER,best["prefix"],best["bitmap"]]
    orders=[[names[(j+i)%4] for j in (0,1,3,2)] for i in range(4)]
    require(all(len(set(col))==4 for col in zip(*orders,strict=True)) and
            Counter((a,b) for order in orders for a,b in zip(order,order[1:]))==
            Counter((a,b) for a in names for b in names if a!=b),"Unbalanced schedule")
    return names,orders


def metrics(names,rows):
    def measure(method,field):
        def total(k,subset):
            return [sum(r["ns"][k][j][field] for r in subset) for j in range(4)]
        def rates(k,subset):
            return [x/y for x,y in zip(total(k,subset),total(method,subset),strict=True)]
        def compare(k):
            ratios=rates(k,rows)
            return dict(median=median(ratios),batches=ratios,small=median(rates(k,rows[:2])),
                        compressed=median(rates(k,rows[2:])),per_case=[median(rates(k,[r])) for r in rows])
        return dict(total=total(method,rows),vs_r2=compare("r2"),vs_shared=compare(WINNER))
    return {k:{scope:measure(k,scope) for scope in ("verified","callback")} for k in names}


def run():
    start=now()
    names,schedule0=schedule()
    seen={r["packet"] for n in ("basis_search","check_phase") for r in read(n)["rows"]}
    with ExitStack() as stack:
        engines,images,build_ns=search.compile_all(stack,names)
        training=read("basis_search")
        require(all(images[k]==training["images"][k] for k in names[1:]),"Unpinned method")
        jobs=[]
        rows=[]
        for i,shape in enumerate(CASES):
            begin=now()
            seed=SEED+i
            case,data=search.fixture(shape,seed,i%3==0)
            elapsed=now()-begin
            require(digest(case.pkt) not in seen,"Reused input")
            seen.add(digest(case.pkt))
            jobs.append((case,data,shape[3]))
            rows.append(dict(shape=list(shape),seed=seed,packet=digest(case.pkt),ns={k:[] for k in names},
                             unseeded=i%3==0,generate_ns=elapsed))
        for j,order in enumerate(schedule0):
            for i,(case,data,hard) in enumerate(jobs):
                row=rows[i]
                prior=None
                for name in order:
                    reply,report,ns=search.sample(engines[name],case,data,hard)
                    if prior is None:
                        prior=reply
                    require(prior==reply,"Changed tapes, output or side effects "+str((i,j,name)))
                    row["ns"][name].append(ns)
                ids=[digest(v) for v in prior]
                require(ids==row.setdefault("answers",ids) and report==row.setdefault("report",report),
                        "Second visit mismatch")
    files=(Path(__file__),HERE/"basis_search.json",HERE/"basis_search.py",HERE/"check_live_ritz.py")
    return dict(scope="Native, prepared packet through verification of numerical answer and exact tape closure",
                names=names,orders=schedule0,images=images,rows=rows,summary=metrics(names,rows),build_ns=build_ns,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
