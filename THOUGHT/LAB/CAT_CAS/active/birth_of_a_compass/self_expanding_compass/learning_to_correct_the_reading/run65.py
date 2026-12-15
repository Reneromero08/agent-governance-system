"""Generate fresh questions after the freeze and recreate every plan during replay.

FRAME: bridge
CONSTRUCTION INPUTS: inherited transition machine and phase gains, synthetic suffixes, anonymous families and legal triples
VERIFICATION INPUTS: every fault position including the reference, shifted frames, failed menus, work and rollback
CARRIER: catalytic_tape
REPRO: python -B run65.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a policy for correcting the observation that changes the meaning of all the others
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with one adversarial quarter-turn substitution
"""
from collections import Counter,defaultdict
from itertools import combinations
from random import Random
import sys
from source65 import require,digest,hashes,seal,parent
from carrier65 import load,train
from plan65 import compile_engine,prepare,build,validate_limits
from replay65 import replay,alphabet
import cases64 as families

READER = "c3bb231213733efe4378d224652de20edf482f71fb4c2dc3c76b1d62a515161a"
STANDARD = ("learn","peak","six","size","dual","greedy","alternate")
ALL = STANDARD+("greedy_peak","greedy_six","greedy_size","no_cap","trusted",
                "base","fixed","early","order")


def frozen():
    return dict(previous=families.inputs(),source=parent.hashes("cases64.py"),
                current=hashes("run65.py","source65.py","school65.py","carrier65.py",
                               "replay65.py","solver65.cpp","plan65.py","protocol.md"))


def panels():
    for size,num in [(4,16),(5,3)]:
        maps = families.atlas(size)
        for j in range(num):
            W,D,c = families.present(maps,size*size,65150000+size*100+j)
            require({w^((1<<(size*size))-1) for w in W}==set(W),"complement")
            if size==4:
                yield "B4",W,D,8,c,ALL
                yield "B4short",W,D,7,c,("learn",)
            else:
                yield "B5",W,D,10,c,STANDARD
                yield "B5short",W,D,9,c,STANDARD
    groups = families.grouping()
    for j in range(6):
        V,D,c = families.present(groups,15,65200700+j)
        W = [w for w in V if w]
        require({1<<j for j in range(15)}<=set(W),"missing singleton")
        yield "linked",W,D,10,c,STANDARD
        yield "linkedShort",W,D,9,c,("learn","dual")
        yield "zero",V,D,10,c,("learn",)
    graph = families.topology()
    for n in (20,21):
        for j in range(12):
            _,W,D,_,c,_ = families.sparse(graph,n,11,6,65360000+n*100+j,65450000+n*100+j)
            yield "sparse",W,D,6,c,STANDARD
            if len(W)>1:
                delta = min((x^y for x,y in combinations(W,2)),key=lambda v:(v.bit_count(),v))
                lean = [q for q in D if not any(delta>>i&1 for i in q)]
                require(len(lean)>=7,"blind deck")
                yield "blind",W,lean,6,dict(c,pairs=len(W)*(len(W)-1)//2),("learn",)


def panel(i,case,exe,lut,code,prog,cap):
    name,W,D,k,c,arms = case
    m = len(W)*2
    bank = prepare(W,D,code)
    results = {}
    for arm in arms:
        V,Q,raw = W,D,bank
        if arm=="order":
            V,Q = W[::-1],D[:]
            Random(653937+i).shuffle(Q)
            raw = prepare(V,Q,code)
        work,tree,stamp = build(exe,raw,m,len(Q),k,prog,arm)
        require(work["cap"]==cap[k],"wrong limit")
        report = {}
        if work["ok"]:
            mode = "trusted" if arm=="trusted" else "full"
            report = replay(lut,V,Q,k,work["ref"],tree,work["layout"],mode)
            if arm=="trusted":
                extra = replay(lut,V,Q,k,work["ref"],tree,work["layout"],"stale")
                report.update({"stale_"+key:v for key,v in extra.items()})
            require(name not in ("blind","zero","linkedShort","B4short") and
                    arm not in ("base","fixed","early"),"counterexample to obstruction")
        results[arm] = [stamp,work,report]
    return dict(i=i,name=name,msg=m,questions=len(D),k=k,public=digest(case),inputs=c,arms=results)


def run(mode):
    lock = frozen()
    code,program,key = load()
    require(key==READER,"image")
    cap = validate_limits(program)
    exe = compile_engine()
    lut,checks = alphabet()
    rows = []
    totals = defaultdict(lambda:defaultdict(Counter))
    for i,case in enumerate(panels()):
        row = panel(i,case,exe,lut,code,program,cap)
        rows.append(row)
        name = row["name"]
        for arm,(_,work,obs) in row["arms"].items():
            stats = totals[name][arm]
            stats.update(panels=1,tasks=row["msg"])
            stats.update({"plan_"+k:v for k,v in work.items()})
            stats.update({k:v for k,v in obs.items() if k!="max_depth"})
            stats["max_depth"] = max(stats["max_depth"],obs.get("max_depth",0))
        if name in ("B4","B5","B5short","linked") or i%12==0:
            print(i,name,row["msg"]," ".join(a for a,(_,w,o) in row["arms"].items()
                                            if w["ok"]),flush=True)
    require(lock==frozen(),"drift")
    for name,data in totals.items():
        print(name," ".join(a+"="+str(s["plan_ok"]) for a,s in data.items()),flush=True)
    seal("results65",dict(reader=key,sources=lock,prices=list(program),free=cap,
                          alphabet=checks,rows=rows,totals=totals),mode)


if __name__=="__main__":
    mode = sys.argv[1]
    require(mode in ("record","check"),"unknown mode")
    if mode=="check":
        train(mode)
    run(mode)
