"""Balanced signs as a held-out input distribution for the selected Walsh build.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test the dependence of verified speed on the planted clause distribution
BRANCH_STATUS: OPEN
OFF_MOONSHOT: high rank W561 with a known witness used only to generate inputs
CARRIER: catalytic_tape
GEOMETRY: 1980 parity words per input, original dirty tapes and byte sinks
TAPE-NATIVE LOOP: execute both search arms and verify the solution from the raw packet
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/balanced_cnf.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import json
from pathlib import Path
import random
from statistics import median

import walsh_search as ws
from walsh_search import clock,require,HERE,digest,host,op,search,build,data

RESULT=json.loads((HERE/"walsh_search.json").read_bytes())
WINNER=RESULT["winner"]
START=0x56dc9700
PAIRS=18
SIZES=(96,320,656)
KINDS=("uniform","balanced")


def make(seed,m,kind):
    # Separate random streams keep both the variable triples and all
    # permutation choices equal within a pair, including raw clause order.
    rng=random.Random(seed)
    backbone=data.backbone(rng,232,220)
    x=rng.getrandbits(232)
    signs=random.Random(seed^0xb3ca56)
    rows=[]

    def value(t):
        return sum(((x>>a)&1)<<i for i,a in enumerate(t))

    for t in backbone:
        p=value(t).bit_count()&1
        for mask in range(8):
            if mask.bit_count()%2!=p:
                v=[(a,(mask>>i)&1) for i,a in enumerate(t)]
                rng.shuffle(v)
                rows.append(tuple(a for a,b in v)+(sum(b<<i for i,(a,b) in enumerate(v)),))
    for _ in range(m):
        v=rng.sample(range(232),3)
        # Uniform nonzero truth mask, or odd parity with uniform
        # one- and two-coordinate marginals. Both always satisfy.
        mask=signs.choice((1,2,4,7)) if kind=="balanced" else signs.randrange(1,8)
        rows.append((*v,value(v)^mask))
    rng.shuffle(rows)
    require(all(value(t[:3])!=t[3] for t in rows),"Bad witness")
    raw=data.raw(seed,232,rows,6000)
    return op.packet(56,raw,seed^0x7a5619,"paired"+str(seed))


def order(i,j):
    pair=("r2",WINNER)
    if (i+j)%2:
        pair=pair[::-1]
    return (pair,pair[::-1],pair,pair[::-1])


def measure(pkt,orders,runners,checker,obs):
    costs={k:dict(prepare=[],kernel=[],total=[],verify=[]) for k in orders[0]}
    truth=None
    for turn in orders:
        for k in turn:
            begin=clock()
            job=host.Prepared(pkt,checker)
            ready=clock()
            out,elapsed=job.invoke(runners[k],True)
            called=clock()
            verdict=checker.verify(pkt,out)
            end=clock()
            if truth is None:
                truth=out
            require(out==truth,"Answer changed")
            row=costs[k]
            row["prepare"].append(ready-begin)
            row["kernel"].append(elapsed)
            row["verify"].append(end-called)
            row["total"].append(end-begin)
            del job
    require(verdict==ws.cases.verify(pkt,truth) and verdict["status"]=="SAT"
            and verdict["rank"]==verdict["rows"]==220,"Undecided or changed rank")
    return dict(answer=verdict,order=orders,packet=digest(pkt),reply=digest(truth),input_bytes=len(pkt),
                output_bytes=len(truth),cost=costs,**ws.audit(pkt,truth,obs))


def summarize(rows):
    out=search.summarize(rows,WINNER)
    out["hundredfold"]=sum(search.rate(r,"r2",WINNER,"total")>=100 for r in rows)
    out["hybrid_median"]=median(r["answer"]["hybrid"] for r in rows)
    out["aggregate_ratio"]=out["verified_per_second"][WINNER]/out["verified_per_second"]["r2"]
    out["including_generation"]={k:len(rows)*1e9/sum(r["generate"]+median(r["cost"][k]["total"])
                                 for r in rows) for k in ("r2",WINNER)}
    return out


def run():
    require(__debug__,"Do not run under -O")
    with ExitStack() as stack:
        runners,obs,clocks={},{},{}
        begin=clock()
        checker=host.Checker(stack)
        clocks["checker"]=clock()-begin
        require(checker.image==json.loads((HERE/"verified_cnf.json").read_bytes())["checker"],"Checker drift")
        for tag,k,compiler in (("r2","r2",search),("selected",WINNER,build)):
            start=clock()
            runners[k],_,image=compiler.compile_host(stack,k)
            clocks[k]=clock()-start
            fn,read,audit=compiler.compile_host(stack,k,True)
            obs[tag]=(fn,read)
            require(dict(**image,instrumented=audit)==RESULT["images"][k],"Compiler drift")
        rows={name:[] for name in KINDS}
        for i in range(PAIRS):
            seed=START+i
            m=SIZES[i%len(SIZES)]
            packets={}
            for kind in (KINDS if i%2==0 else KINDS[::-1]):
                begin=clock()
                pkt=make(seed,m,kind)
                generation=clock()-begin
                packets[kind]=pkt
                row=measure(pkt,order(i,KINDS.index(kind)),runners,checker,obs)
                rows[kind].append(dict(**row,seed=seed,profile=kind,m=m,generate=generation))
            a,b=packets.values()
            require(a[:84]==b[:84] and a!=b and all(a[84+i::4]==b[84+i::4] for i in range(3)),"Pair drift")
    pins=(Path(__file__),HERE/"walsh_search.json")
    return dict(scope="Matched native execution with independent proof checks. No guest boots.",
                winner=WINNER,build_ns=clocks,panels=rows,summary={k:summarize(v) for k,v in rows.items()},
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
