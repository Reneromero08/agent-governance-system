"""Compare identical held packets on four complete numerical callbacks.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: measure the selected guarded solver including admission, witnesses and both diagnostics
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/cavity_time.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import json
import resource
from statistics import median
from time import perf_counter_ns as now

import cavity_guard as cg
import cavity_oracle as oracle
from cavity_search import chosen
from cavity_build import b,native,z,g,op,dispatch,Direct,require,digest,read,HERE,MathUnit,U32,PTR,DENSE

SEED=0x69692000
# Public shape, two step counts and whether to force an unsatisfiable cube.
CASES=((4,91,410,16,16,True),(4,600,4096,40,44,True),
       (11,107,541,16,16,True),(14,123,607,16,16,True),(22,159,710,16,16,True),
       (24,217,945,16,16,True),(29,237,1005,16,16,True),(40,308,1471,16,16,True),
       (4,64,86,16,16,False),(11,76,232,16,16,False),(14,92,283,16,16,False),
       (22,154,532,16,16,False),(24,163,491,16,16,False),(29,184,562,16,16,False),(40,204,657,16,16,False))
NAMES=("r2","compiled","unchecked","checked")
GROUPS={"all":tuple(range(len(CASES))),"direct":(0,1,8),"six":tuple(range(2,8)),
        "early":tuple(range(8,len(CASES))),"k2":tuple(i for i,x in enumerate(CASES) if x[0]!=4)}


class Control:
    def __init__(self,stack,key):
        if key=="r2":
            s=native.source("r2")
            parent=read("check_phase")["images"]["r2"]
        else:
            require(key=="compiled","Unknown parent")
            s=b.source(DENSE,"half",True)
            parent=read("check_multiplicity")["images"][key]
        require(digest(s.encode())==parent["source"],"Changed control")
        u=stack.enter_context(MathUnit(dispatch(s)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),None)

    def invoke(self,job):
        return job.invoke(self.entry)


def fixture(i):
    code,n,m,bethe,bp,hard=CASES[i]
    seed=SEED+i
    problem=None
    if code==4:
        problem=oracle.draw(seed,n,m,hard,False)
        if not hard:
            problem=([16384]*n,[(abs(a),b,c) for a,b,c in problem[1]])
        body=oracle.pack(problem,bethe,bp)
    else:
        require((bethe,bp)==(16,16),"K2 steps")
        body=z.phase.problem(code,n,m,seed,hard)
    pkt=op.packet(code,body,seed,"cv"+str(seed))
    return (Direct if code==4 else native.Job)(pkt,unseeded=i%3==0),problem


def verify4(job,problem,wire):
    d=json.loads(wire.splitlines()[1])
    soft,rows=problem
    w=d["witness"]
    require(type(w) is str and len(w)==len(soft) and set(w)<=set("01"),"Malformed signs")
    spins=[1 if v=="1" else -1 for v in w]
    final=oracle.errors(rows,spins)
    initial=oracle.errors(rows,[1 if x>0 else -1 for x in soft])
    for k,expected in (("n_vars",len(soft)),("m_clauses",len(rows)),("opcode",4),("initial_unsat",initial),
                       ("final_unsat",final),("initrd_bytes",len(job.pkt)),("tape_bytes",16384),
                       ("mb_magic_ok",True),("op_name","WALL4_BETHE_RBP_CAVITY"),
                       ("nk_corrupt_detected",d["corrupt_tape_unsat"]>0),("nk_skip_uncompute_detected",True)):
        require(type(d[k]) is type(expected) and d[k]==expected,"Direct result "+k)
    require(type(d["corrupt_tape_unsat"]) is int and 0<=d["corrupt_tape_unsat"]<=len(rows) and
            type(d["after_bethe_unsat"]) is int and final<=d["after_bethe_unsat"]<=initial,"Stage counts")
    return {k:d[k] for k in ("n_vars","initial_unsat","after_bethe_unsat","final_unsat","corrupt_tape_unsat")}


def verify(job,problem,wire,hard):
    if job.code==4:
        return verify4(job,problem,wire)
    return g.check(job.code,job.pkt[64:],wire,hard)


def orders():
    return [[NAMES[(j+i)%4] for j in (0,1,3,2)] for i in range(4)]


def stats(rows):
    def measure(k,base,index,field):
        def paired(indices):
            return [sum(rows[i]["ns"][base][j][field] for i in indices)/
                    sum(rows[i]["ns"][k][j][field] for i in indices) for j in range(4)]
        ratios=paired(index)
        return dict(rounds=ratios,median=median(ratios),per_case=[median(paired([i])) for i in index])
    return {label:{a+"_over_"+b:measure(a,b,index,field) for a,b,field in
             (("checked","r2","verified"),("checked","compiled","verified"),
              ("unchecked","checked","verified"),("unchecked","r2","verified"))} for label,index in GROUPS.items()}


def run():
    start=now()
    mode=chosen()
    rows,jobs=[],[]
    engines,build,images={},{},{}
    with ExitStack() as stack:
        for k in NAMES:
            mark=now()
            engines[k]=(Control(stack,k) if k in NAMES[:2] else cg.Candidate(stack,DENSE,mode,k=="checked"))
            images[k]=engines[k].info
            build[k]=now()-mark
        for i,shape in enumerate(CASES):
            mark=now()
            job,problem=fixture(i)
            rows.append(dict(shape=list(shape),seed=SEED+i,generation_ns=now()-mark,unseeded=i%3==0,
                             packet=digest(job.pkt),ns={k:[] for k in NAMES}))
            jobs.append((job,problem))
        for order in orders():
            for row,(job,problem) in zip(rows,jobs,strict=True):
                original=None
                for k in order:
                    begin=now()
                    reply,callback=engines[k].invoke(job)
                    done=now()
                    report=verify(job,problem,reply[0],row["shape"][-1])
                    end=now()
                    require(end>done and done-begin>=callback>0,"Timer")
                    if original is None:
                        original=reply
                    ids=list(map(digest,reply))
                    require(reply==original and ids==row.setdefault("answers",ids) and
                            report==row.setdefault("report",report),"Mismatch "+str((row["shape"],k)))
                    row["ns"][k].append(dict(verified=end-begin,callback=callback,reader=end-done))
    pins=("cavity_search.json","multiplicity_guest_plan.json","cavity_guard.py","cavity_time.py")
    return dict(rows=rows,mode=mode,orders=orders(),stats=stats(rows),images=images,build_ns=build,
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
