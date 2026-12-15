"""Time full queues of prepared OP56 packets and falsify aggregate speedups.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test whether a hundredfold verified native rate persists on independent seeds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite raw 3-CNF inference
CARRIER: catalytic_tape
GEOMETRY: repeated two-tape calls with a fresh initialization and recovery snapshots for every job
TAPE-NATIVE LOOP: solve, verify, compare all bytes, count only SAT or UNSAT, commit ordered hashes
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cnf_throughput.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import median
import struct

import balanced_cnf as b
from balanced_cnf import host,clock,op,require,digest,HERE,search,build,WINNER

NAMES=("original","replication","fresh")
NEXT=0x56e64000
PAIR=("r2",WINNER)
ORDER=(PAIR,PAIR[::-1],PAIR[::-1],PAIR)


def jobs(name):
    if name=="original":
        for i,kind in enumerate(search.MAIN):
            seed=0x56f14100+i
            yield b.data.make(kind,seed),"UNSAT" if kind=="parity" else "SAT"
    else:
        require(name in ("replication","fresh"),"Profile")
        seed=b.START if name=="replication" else NEXT
        for i in range(b.PAIRS):
            for kind in (b.KINDS if i%2==0 else b.KINDS[::-1]):
                yield b.make(seed+i,b.SIZES[i%3],kind),"SAT"


def execute(packets,fn,checker):
    start=clock()
    receipt=hashlib.sha256()
    done=0
    for pkt,expected in packets:
        job=host.Prepared(pkt,checker)
        out,_=job.invoke(fn,True)
        result=checker.verify(pkt,out)
        require(expected==result["status"] and expected in ("SAT","UNSAT"),"Unverified job")
        receipt.update(hashlib.sha256(pkt).digest()+hashlib.sha256(out).digest())
        done+=1
        del job,out,result
    return receipt.hexdigest(),done,clock()-start


def metrics(row,clocks):
    totals={key:median(row["ns"][key]) for key in PAIR}
    n=len(row["jobs"])
    ratios=[x/y for x,y in zip(row["ns"]["r2"],row["ns"][WINNER],strict=True)]
    compiled={k:clocks[k]+clocks["checker"] for k in PAIR}
    cold={k:totals[k]+row["generation"]+compiled[k] for k in PAIR}
    return dict(jobs=n,median_ns=totals,jobs_per_second={k:n*1e9/t for k,t in totals.items()},
                ratio=totals["r2"]/totals[WINNER],paired=ratios,including_generation=(totals["r2"]+row["generation"])/
                (totals[WINNER]+row["generation"]),including_generation_and_build=cold["r2"]/cold[WINNER])


def run():
    require(__debug__,"Do not run under -O")
    with ExitStack() as stack:
        fn,clocks,panels={},{},{}
        begin=clock()
        checker=host.Checker(stack)
        clocks["checker"]=clock()-begin
        require(checker.image==json.loads((HERE/"verified_cnf.json").read_bytes())["checker"],"Checker")
        for k,compiler in (("r2",search),(WINNER,build)):
            begin=clock()
            fn[k],_,image=compiler.compile_host(stack,k)
            clocks[k]=clock()-begin
            require(all(b.RESULT["images"][k][a]==v for a,v in image.items()),"Image")
        for name in NAMES:
            begin=clock()
            packets=list(jobs(name))
            generation=clock()-begin
            answers=[]
            receipt=hashlib.sha256()
            # Independent validation of every new queue before timing.
            for pkt,expected in packets:
                out,_=op.Call(pkt).invoke(fn[WINNER],True)
                verdict=b.ws.cases.verify(pkt,out)
                require(verdict["status"]==expected,"Reference witness")
                answers.append([digest(pkt),digest(out),expected,verdict["hybrid"]])
                receipt.update(hashlib.sha256(pkt).digest()+hashlib.sha256(out).digest())
            row=dict(jobs=answers,aggregate=receipt.hexdigest(),bytes=sum(len(p) for p,_ in packets),
                     generation=generation,ns={k:[] for k in PAIR})
            for order in ORDER:
                for k in order:
                    trace,count,elapsed=execute(packets,fn[k],checker)
                    require(trace==row["aggregate"] and count==len(packets),"Queue mismatch")
                    row["ns"][k].append(elapsed)
            panels[name]=row
    pins=(Path(__file__),HERE/"balanced_cnf.json")
    return dict(scope="Native queues, input bytes through verified solution and ordered digest. No QEMU.",
                winner=WINNER,order=ORDER,panels=panels,build_ns=clocks,
                summary={k:metrics(row,clocks) for k,row in panels.items()},
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
