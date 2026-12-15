"""Time whole solver callbacks with and without multiplicity compilation.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure verified native speed, including pivot construction, path changes and cost on sparse controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_time.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import json
from pathlib import Path
import random
import resource
from statistics import median
import struct
from time import perf_counter_ns as now

import multiplicity_search as search
from multiplicity_search import b,z,require,read,digest,HERE
from multiplicity_build import g,native,op,DENSE
import basis_confirm as panels

SEED=0x4b439000
# (operator, variables, clauses, distinct base triples or zero, hard)
SHAPES=((11,5,3200,2,False),(14,16,1433,12,False),(22,5,1800,2,False),
        (24,32,1611,19,False),(29,40,1800,130,False),(40,70,1880,235,True),
        (11,80,380,0,True),(14,87,396,0,True),(22,136,577,0,True),
        (24,176,754,0,True),(29,269,1157,0,True),(40,395,1900,0,True))
NAMES=("r2",DENSE,"compiled",g.FAST)


def choice():
    study=read("multiplicity_search")
    for k,sha in study["sources"].items():
        z.build.pin(HERE/k,sha)
    winner=search.choose(study["training"])
    require(study["winner"]==winner and search.score(study["held"],("r2",winner))==study["stats"],"Selection")
    return winner


def fixture(i):
    code,n,m,groups,hard=SHAPES[i]
    seed=SEED+i
    data=z.phase.problem(code,n,m,seed,hard)
    if groups:
        rng=random.Random(seed)
        triples=([(1,2,3),(1,4,5)] if n==5 else [tuple(rng.sample(range(1,n+1),3)) for _ in range(groups)])
        rows=[]
        if hard:
            rows.extend(struct.iter_unpack("<3h",z.phase.problem(code,3,8,seed,True)[248 if code==40 else 24:]))
        while len(rows)<m:
            triple=list(triples[len(rows)%groups])
            rng.shuffle(triple)
            if n!=5:
                triple=[v*(1 if j==0 and not hard else rng.choice((-1,1))) for j,v in enumerate(triple)]
            rows.append(tuple(triple))
        rng.shuffle(rows)
        data=data[:248 if code==40 else 24]+b"".join(struct.pack("<3h",*t) for t in rows)
    pkt=op.packet(code,data,seed,"multi"+str(seed))
    return native.Job(pkt,None,i%3==1),data


def orders():
    return [[NAMES[(j+i)%4] for j in (0,1,3,2)] for i in range(4)]


def stats(rows):
    def measure(key,base,field):
        def paired(subset):
            return [sum(r["ns"][base][j][field] for r in subset)/sum(r["ns"][key][j][field] for r in subset)
                    for j in range(4)]
        return dict(median=median(paired(rows)),whole=paired(rows),repeated=median(paired(rows[:6])),
                    fresh=median(paired(rows[6:])),per_case=[median(paired([r])) for r in rows])
    return {k:{label:measure(k,base,field) for label,base,field in
                (("vs_r2","r2","verified"),("vs_checked",DENSE,"verified"),("callback","r2","callback"))}
            for k in NAMES}


def run():
    start=now()
    route=choice()
    rows=[]
    jobs=[]
    engines,build_ns,images={},{},{}
    with ExitStack() as stack:
        for key in NAMES:
            t=now()
            if key=="r2":
                engines[key],images[key]=native.compile_host(stack,key)
                require(images[key]==read("check_phase")["images"]["r2"],"Baseline")
            else:
                engines[key]=b.Candidate(stack,DENSE if key=="compiled" else key,None if key==DENSE else route)
                images[key]=engines[key].info
            build_ns[key]=now()-t
        for i,shape in enumerate(SHAPES):
            t=now()
            job,data=fixture(i)
            jobs.append((job,data))
            rows.append(dict(packet=digest(job.pkt),seed=SEED+i,shape=list(shape),generation=now()-t,
                             ns={key:[] for key in NAMES},unseeded=i%3==1))
        for order in orders():
            for row,(job,data) in zip(rows,jobs,strict=True):
                original=None
                for k in order:
                    runner=engines[k]
                    begin=now()
                    reply,callback=job.invoke(runner) if k=="r2" else runner.invoke(job)
                    done=now()
                    report=g.check(job.code,data,reply[0],row["shape"][-1])
                    end=now()
                    require(end>done and done-begin>=callback>0,"Timer")
                    if original is None:
                        original=reply
                    ids=list(map(digest,reply))
                    require(reply==original and ids==row.setdefault("answers",ids) and
                            report==row.setdefault("report",report),"Changed outcome "+str((row["shape"],k)))
                    row["ns"][k].append(dict(callback=callback,verified=end-begin,reader=end-done))
    pins=(Path(__file__),HERE/"multiplicity_search.json",HERE/"basis_guard.py",HERE/"check_basis.json")
    return dict(route=route,rows=rows,orders=orders(),stats=stats(rows),images=images,build_ns=build_ns,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
