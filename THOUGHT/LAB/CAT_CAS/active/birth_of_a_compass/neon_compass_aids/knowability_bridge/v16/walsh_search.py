"""Measure exact Walsh acceleration against both earlier W561 implementations.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: accelerate high-rank parity-coupled 3-CNF under the full verification cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite solver experiments
CARRIER: catalytic_tape
GEOMETRY: at most 1980 occupied words and one phase-shared clean index
TAPE-NATIVE LOOP: bind the input, check both entire tapes and verify the full-clause proof
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/walsh_search.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
from itertools import permutations
import json
from pathlib import Path
from statistics import geometric_mean

import walsh_build as build
import walsh_cases as data
import verified_cnf as host
from verified_cnf import clock,op,require,digest,HERE,CHOICE,SEARCH,cases,search
from check_flip import observe

FAMILIES={"matched":("parity","planted")*6,"regular":("r96","r320","r656")*4,
          "exact":("cold",)*6,"stress":("wide","walk","small","plain","limit","repeated")}
START=0x56c82000
TRAIN=0x56c61000


def scores(rows):
    return {k:geometric_mean(search.rate(r,CHOICE,k,"total") for r in rows) for k in build.METHODS}


def select(rates,layouts):
    return search.select(rates,layouts)


def summarize(rows,method):
    report=search.summarize(rows,method)
    solved=[r for r in rows if r["answer"]["status"]!="UNKNOWN"]
    if solved:
        report["verified_per_second"][CHOICE]=len(solved)*1e9/sum(
            search.median(r["cost"][CHOICE]["total"]) for r in solved)
        report["vs_index"]=search.median(search.rate(r,CHOICE,method,"total") for r in solved)
        report["hundredfold"]=sum(search.rate(r,"r2",method,"total")>=100 for r in solved)
    return report


def schedule(labels,i):
    # Every permutation once on held inputs. Two reverse orders in tuning.
    p=list(permutations(labels))
    return [p[i%len(p)],p[i%len(p)][::-1]] if labels[0]==CHOICE else p[i%6:]+p[:i%6]


def audit(pkt,truth,obs):
    a=observe(obs["r2"],pkt)
    b=observe(obs["selected"],pkt)
    require(a[:3]==b[:3] and a[0]==truth,"Instrumented walks disagree")
    return dict(steps=b[2],mode=b[3],trace=b[1])


def trial(name,seed,orders,runners,checker,obs):
    begin=clock()
    pkt=data.make(name,seed)
    generation=clock()-begin
    costs={k:dict(prepare=[],kernel=[],verify=[],total=[]) for k in orders[0]}
    truth=None
    for order in orders:
        for k in order:
            begin=clock()
            job=host.Prepared(pkt,checker)
            ready=clock()
            out,elapsed=job.invoke(runners[k],True)
            called=clock()
            verdict=checker.verify(pkt,out)
            end=clock()
            cost=costs[k]
            cost["prepare"].append(ready-begin)
            cost["kernel"].append(elapsed)
            cost["verify"].append(end-called)
            cost["total"].append(end-begin)
            if truth is None:
                truth=out
            require(truth==out,"Result drift "+name)
            del job
    require(cases.verify(pkt,truth)==verdict,"Reference proof")
    if name in data.EXTRA:
        require(verdict["status"]=="SAT" and verdict["rows"]==verdict["rank"]==220,"Regular result")
    row=dict(answer=verdict,profile=name,seed=seed,packet=digest(pkt),reply=digest(truth),generate=generation,
             input_bytes=len(pkt),output_bytes=len(truth),order=orders,cost=costs)
    if obs:
        row.update(audit(pkt,truth,obs))
    return row


def run():
    require(__debug__,"Do not run under -O")
    images,layouts,clocks,runners,obs={},{},{},{},{}
    with ExitStack() as stack:
        begin=clock()
        checker=host.Checker(stack)
        check_ns=clock()-begin
        prior=json.loads((HERE/"verified_cnf.json").read_bytes())
        require(checker.image==prior["checker"],"Independent checker changed")
        for k in ("r2",CHOICE,*build.METHODS):
            begin=clock()
            compiler=build if k in build.METHODS else search
            runners[k],_,images[k]=compiler.compile_host(stack,k)
            clocks[k]=clock()-begin
            if k in build.METHODS:
                layouts[k]=build.preflight(k)
                require(layouts[k]["static_bytes"]==SEARCH["layouts"][build.METHODS[k]]["static_bytes"],
                        "Extra static workspace")
            else:
                require(all(SEARCH["images"][k][a]==v for a,v in images[k].items()),"Index compiler drift")
            for tag,pkt,ok,sha in cases.published():
                raw,_=host.Prepared(pkt,checker).invoke(runners[k],ok)
                require(digest(raw)==sha,"Prior bytes "+tag)
                if ok:
                    checker.verify(pkt,raw)
        tuning=[trial(name,TRAIN+i,schedule((CHOICE,*build.METHODS),i),runners,checker,None)
                for i,name in enumerate(data.ALL)]
        rates=scores(tuning)
        winner=select(rates,layouts)
        for tag,method,compiler in (("r2","r2",search),("selected",winner,build)):
            fn,read,image=compiler.compile_host(stack,method,True)
            obs[tag]=(fn,read)
            images[method]["instrumented"]=image
        panels={}
        for j,(label,names) in enumerate(FAMILIES.items()):
            panels[label]=[trial(name,START+0x100*j+i,schedule(("r2",CHOICE,winner),i),runners,checker,obs)
                           for i,name in enumerate(names)]
        traced=host.peaks(runners[winner],checker)
    pins=(Path(__file__),HERE/"walsh_build.py",HERE/"walsh_cases.py",HERE/"walsh.h",HERE/"verified_cnf.json")
    return dict(scope="Native, including matched proof checks. Zero guest boots.",images=images,layouts=layouts,
                build_ns=clocks,checker_ns=check_ns,tuning=tuning,rates=rates,winner=winner,panels=panels,
                summary={k:summarize(rows,winner) for k,rows in panels.items()},peak_traced_bytes=traced,
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
