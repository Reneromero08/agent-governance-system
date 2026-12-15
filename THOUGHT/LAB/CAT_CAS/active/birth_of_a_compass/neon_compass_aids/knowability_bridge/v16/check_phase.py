"""Check the selected shared storage with interleaved native legacy calls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve all nine numerical paths, work words, bus and diagnostic outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: isolated callbacks and seeded or arbitrary tape inputs
CARRIER: catalytic_tape
GEOMETRY: two guarded full arrays per job plus 36 rows of clean shared storage
TAPE-NATIVE LOOP: bind, disturb, compute, restore, verify bytes, witness, capsule and diagnostic differences
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_phase.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import itertools
import json
from pathlib import Path
import random
from statistics import median
import struct
import time

import native_phase as native
import check_live_ritz as ritz
from native_phase import op,digest,require,K2,OPS,HERE

STUDY=json.loads((HERE/"phase_search.json").read_bytes())
WINNER=STUDY["winner"]
PAIR=("r2",WINNER)
BUS=(0x53544552,1027,4933,2,2791,120,173,717)


def problem(code,n,m,seed,hard,adaptive=False):
    require(code in K2 and 3<=n<=520 and 8<=m<=3200,"Dimensions")
    rng=random.Random(seed)
    rows=[tuple(v*(j+1) for j,v in enumerate(t)) for t in itertools.product((-1,1),repeat=3)] if hard else []
    while len(rows)<m:
        a,b,c=rng.sample(range(1,n+1),3)
        rows.append((a*(rng.choice((-1,1)) if hard else 1),b*rng.choice((-1,1)),c*rng.choice((-1,1))))
    rng.shuffle(rows)
    ctl={11:(12,0),14:(16,8),22:(2,seed),24:(2,int(adaptive)),29:(2,int(adaptive)),40:(2,145)}
    capsule=b"HOLOCP10"+bytes(216) if code==40 else b""
    return struct.pack("<6I",n,m,16,16,*ctl[code])+capsule+b"".join(struct.pack("<3h",*t) for t in rows)


def plan():
    # Switch away from and back to the 36-row bank. The three other
    # operations use the same bytes for entirely different data.
    ladders=native.ladders()
    for j,code in enumerate((14,10,22,35,24,12,11,40,29,22,14)):
        i=0x4b421000+j
        body=problem(code,16+j,100+j,i,True) if code in K2 else (
            struct.pack("<5I",1,250,195,148,0) if code==35 else ladders[code])
        yield "alternate",code,i,body,None,False,code in K2
    for j,code in enumerate(K2):
        for a in (0,1):
            i=0x4b422000+2*j+a
            yield "arbitrary",code,i,problem(code,15+j,60,i,bool(a)),None,True,bool(a)
    for j,code in enumerate((22,24,29,40,11,14,24,29)):
        i=0x4b423000+j
        yield "routed",code,i,problem(code,24+j,100,i,True,True),BUS if j<6 else (0,)*8,True,True
    for j,code in enumerate(K2):
        i=0x4b424000+j
        yield "paired",code,i,problem(code,92+5*j,320+12*j,i,True),None,False,True
    for j,code in enumerate((11,22)):
        i=0x4b425000+j
        yield "maximum",code,i,problem(code,520,3200,i,True),None,False,True


def bad_packets():
    for code in K2:
        body=problem(code,19,40,9,True)
        skip=248 if code==40 else 24
        for size in (0,23,len(body)-1):
            yield code,body[:size]
        for at,value in ((0,0),(0,521),(4,3201),(4,0xffffffff)):
            yield code,body[:at]+struct.pack("<I",value)+body[at+4:]
        for value in (0,20,-20,-32768):
            yield code,body[:skip]+struct.pack("<h",value)+body[skip+2:]
    for code,body in native.ladders().items():
        header=136 if code==10 else 160
        count,=struct.unpack_from("<I",body,header-4)
        start=header+((2*count+3)&~3)
        for index,value in ((0,16),(header-40,2),(header-36,0),(header-32,716),
                            (header-24,714),(header-20,0xffffffff),(header-4,4097),(start+32,161)):
            yield code,body[:index]+struct.pack("<I",value)+body[index+4:]
        for index in (header,header+2,start+1,start+17,start+36):
            yield code,body[:index]+b"\xff"+body[index+1:]
        yield code,body[:-1]


def verify(code,body,wire,hard):
    d=json.loads(wire.splitlines()[1])
    if code in K2:
        ritz.verify(code,body,d,False)
        require(d["n_vars"]==struct.unpack_from("<I",body)[0] and (not hard or d["final_unsat"]>0),"Witness")
        if hard and code==14:
            require(d["vecs_tried"]==8,"Early deflation")
        if hard and code in (22,24,29):
            require(d["cycles_used"]==d.get("eff_cycles",2),"Missing restart")
        return {k:d[k] for k in ("n_vars","final_unsat","cycles_used","vecs_tried","solved") if k in d}
    if code==35:
        t=d["tiers"]["sl11_a"]
        require(t["and_errs"]==t["nc1_errs"]==0 and t["gate_ok"]==1024,"SL errors")
        return t
    sizes=(64,512,4096) if code==10 else (100,1000,10000)
    require(all(d[f"and{n}_errs"]==0 for n in sizes),"Tree errors")
    return {k:v for k,v in d.items() if k.endswith("_leaf_evals")}


def metrics(rows):
    subset=[r for r in rows if r["category"]=="paired"]
    ratios={str(r["code"]):median(a/b for a,b in zip(r["ns"]["r2"],r["ns"][WINNER],strict=True)) for r in subset}
    return dict(cases=len(subset),ratios=ratios,median=median(ratios.values()),wins=sum(v>1 for v in ratios.values()))


def run():
    runners,images,clocks={},{},{}
    rows=[]
    with ExitStack() as stack:
        for method in PAIR:
            begin=time.perf_counter_ns()
            runners[method],images[method]=native.compile_host(stack,method)
            clocks[method]=time.perf_counter_ns()-begin
        _,admit,poison=runners[WINNER]
        bad=[]
        for code,body in bad_packets():
            require(admit(code,body,len(body))==0,"Malformed data accepted "+str((code,len(body))))
            bad.append([code,digest(body)])
        for i,(category,code,seed,body,bus,unseeded,hard) in enumerate(plan()):
            pkt=op.packet(code,body,seed,"phase"+str(seed))
            case=native.Job(pkt,bus,unseeded)
            truth=None
            times={k:[] for k in PAIR}
            pair=PAIR if i%2==0 else PAIR[::-1]
            orders=[pair,pair[::-1]]*2 if category=="paired" else [pair]
            if category=="arbitrary":
                poison(0x55 if hard else 0xaa)
            for order in orders:
                for k in order:
                    result,ns=case.invoke(runners[k])
                    times[k].append(ns)
                    if truth is None:
                        truth=result
                    require(result==truth,"Changed wire, bus or diagnostic "+str((category,i,code)))
            wire,primary,diagnostic=truth
            report=verify(code,body,wire,hard)
            rows.append(dict(code=code,seed=seed,category=category,packet=digest(pkt),reply=digest(wire),
                             primary=digest(primary),diag=digest(diagnostic),changed=diagnostic!=case.diag,
                             bus=bus is not None,unseeded=unseeded,order=orders,ns=times,report=report))
    require(set(r["code"] for r in rows)==set(OPS),"Missing calls")
    pins=(Path(__file__),HERE/"native_phase.py",HERE/"check_live_ritz.py",HERE/"phase_search.json",
          HERE/"native_op57.py",HERE/"seal.py")
    return dict(scope="Native callback and receiver, including independent witness and diagnostic comparisons outside clocks.",
                winner=WINNER,images=images,build_ns=clocks,malformed=bad,rows=rows,summary=metrics(rows),
                sources=dict(native.PINS,**{p.name:digest(p.read_bytes()) for p in pins}))


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
