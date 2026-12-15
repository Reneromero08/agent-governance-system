"""Check every possible column boundary and replay packed instructions.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify shared-bank phase changes including unaligned instruction boundaries
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_span24.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import resource
import struct
from time import perf_counter_ns as now

import span_bench as panel
from span_bench import v,tune,u,f,b,d,require,digest,HERE,read
from span24 import U32,PTR,replace
import check_uniform24 as previous
from check_uniform24 import limits,probe,g,phase,PHASE,LIMITS,np,earlier
import check_live_duplex as live

CLUSTERS=(48,64,32)
SEED=panel.bench.SEED+9
MUTATE={
   "first":"span_start(CM.occupied)[0]^=1U;",
   "last":"span_start(CM.occupied)[3U*CM.cut[0]-1U]^=32U;",
   "before":"span_start(CM.occupied)[-1]^=1U;",
   "low_end":"((unsigned char *)&CM)[4U*CM_U-1U]^=1U;",
   "high_start":"((unsigned char *)&CM)[4U*CM_U]^=1U;",
   "high_next":"((unsigned char *)&CM)[4U*CM_U+1U]^=1U;",
   "bad_count":"CM.occupied=CM_U+1U;",
   "bad_commands":"CM.cut[0]=0xffffffffU;",
   "bad_outputs":"CM.cut[1]=0xffffffffU;",
}


def alternate(stack,record):
    old,addr,control=d.host_legacy(stack)
    solver=v.Native(stack,addr=addr)
    require(control==f.TEST["alternating"]["images"]["legacy"] and solver.image==record["images"]["span"],"Owners")
    old[2](0x3b)
    bank=list(phase.plan())
    cases=(*live.prior.answers(),*live.extras(),
           *((pkt,row["frame"],row["proof"]) for pkt,row in zip(panel.jobs(),record["rows"],strict=True)))
    require(len(cases)==56 and len(bank)==39 and len(set(pkt for pkt,_,_ in cases))==56,"Interleaving")
    rows=[]
    chosen={}
    for i,(pkt,target,truth) in enumerate(cases):
        raw,_,ok=b.invoke(solver.entry,pkt)
        require(ok and digest(raw)==target and g.proof.verify(pkt,raw)==truth,"Host frame "+str(i))
        if i<23 and struct.unpack_from("<I",pkt,68)[0]==16641:
            chosen[json.loads(raw.splitlines()[1])["status"]]=(pkt,raw)
        plan=v.schedule(solver)
        if i>=46:
            require(plan==record["rows"][i-46]["span"],"Fresh plan")
        j=i%len(bank)
        _,code,seed,body,bus,unseeded,hard=bank[j]
        other=d.op.packet(code,body,seed,"phase"+str(seed))
        outcome,_=d.phase.Job(other,bus,unseeded).invoke(old)
        ref=PHASE["rows"][j]
        require([digest(z) for z in (other,*outcome)]==[ref[k] for k in ("packet","reply","primary","diag")]
                and phase.verify(code,body,outcome[0],hard)==ref["report"],"Next owner")
        rows.append(dict(packet=digest(pkt),frame=target,plan=plan,legacy=code))
    for code,data in phase.bad_packets():
        require(old[1](code,data,len(data))==0,"Legacy refusal")
    require(g.check_negative(solver.entry,chosen)==f.TEST["alternating"]["negative"],"Failure handling")
    return dict(image=solver.image,legacy=control,rows=rows,malformed=len(PHASE["malformed"]),invalid=16,changed=22)


def bounds(stack):
    helper=(HERE/"span_boundary.h").read_text()
    subject=v.Native(stack,change=lambda x:x+"\n"+helper)
    bins=(U32*3)()
    require(subject.unit.function("span_boundary",U32,PTR)(bins)==1 and sum(bins)==1099847,"Cut positions")
    subject.guard.verify()
    engines=(v.Native(stack),v.Native(stack,policy=f.FORCE,eager=1))
    kinds=Counter()
    sha=hashlib.sha256()
    for i,(expected,reply) in enumerate(LIMITS["cases"]):
        n,data=limits.stars(limits.DEGREES) if i==256 else limits.random_case(i)
        pkt=b.packet(n,data,limits.SEED+i)
        require(digest(pkt)==expected,"Capacity test input")
        for model in engines:
            raw,_,ok=b.invoke(model.entry,pkt)
            require(ok and digest(raw)==reply,"Capacity output")
            kind,mag,*_=v.schedule(model)
            kinds["packed" if mag else str(kind)]+=1
        g.proof.verify(pkt,raw)
        sha.update(struct.pack("<II",len(pkt),len(raw))+pkt+raw)
    require(sha.hexdigest()==LIMITS["ordered_io"],"Capacity transcript")
    for name,deg in (("terms",(*limits.DEGREES,2)),("degree",(256,))):
        n,data=limits.stars(deg)
        pkt=b.packet(n,data,limits.SEED+350)
        raw,_,ok=b.invoke(engines[0].entry,pkt,False)
        require(not ok and digest(pkt)==LIMITS["limits"][name]["packet"] and
                digest(raw)==LIMITS["limits"][name]["frame"],"Limit")
        engines[0].guard.verify()
    return dict(alignment=list(bins),image=subject.image,ordered_io=sha.hexdigest(),plans=dict(kinds))


def trace():
    with ExitStack() as stack:
        rng,image=f.p.build(stack,"stream")
        engine=probe.Probe(stack,d.DEFAULT,v.Native)
        rows=[]
        for offset,groups in enumerate(CLUSTERS):
            rows_in=tune.grouped(groups,SEED)
            r=probe.formula(engine,rng,"groups"+str(groups),16641,rows_in)
            count,pc,ordinary,pairs,single=r["counters"]
            gap=4*(1099846-count)
            require(gap%3==offset and gap<3*pc and 3*pc+2*ordinary<=4399384+gap and
                    count==2*pairs+ordinary and pc==pairs+single,"Boundary fixture")
            require(engine.job.unit.function("u24_test_mag",U32)()==51,"Compressed trace")
            rows.append(r)
        return dict(rows=rows,model=engine.job.image,generator=image)

def damage(name,policy,eager):
    def mutate(src):
        if name in MUTATE:
            marker="    if (fast<0) return -1;"
            return replace(src,marker,marker+"\n    if (CM.answer.values[17]) { "+MUTATE[name]+" }")
        if name in previous.MUTATIONS:
            changed=u.mutate(src,name)
            if name in ("source","sign","kind","end"):
                changed=replace(changed,"((uint8_t *)CM.high.y)[","span_start(CM.occupied)[")
            return changed
        # Inject the original overrides before the 24-bit functions are
        # generated. Check the baseline transform before perturbing it.
        def render(fault):
            return v.extend(u.pack(f.source(policy,d.DEFAULT,fault,None,f.WIDTH),eager))
        require(render(None)==src,"Mutation target drift")
        return render(name)
    return mutate


def faults():
    small=b.packet(8,np.asarray([(1,2,3),(1,4,5)],dtype="<i2"),431)
    multi=b.packet(13,np.array([[1,-2,3],[3,1,-2],[-1,-4,5],[-1,4,5],[5,3,8]],dtype="<i2"),431)
    large=b.packet(4001,f.p.fixture(4001,4001,123,"random"),123)
    seam=b.packet(16641,tune.grouped(64,SEED),SEED)
    prior=read("check_uniform24")["failures"]
    errors={}
    for name in (*earlier.FAULTS,*previous.MUTATIONS,*MUTATE):
        with ExitStack() as stack:
            eager=1 if name in previous.MUTATIONS else panel.bench.choice()[0]
            policy=f.DEFAULT if name=="old_stamp" or name in MUTATE else f.FORCE
            model=v.Native(stack,eager=eager,policy=policy,change=damage(name,policy,eager))
            pkt=large if name in ("jump",*g.FAULTS) else multi if name.startswith("row_") else small
            if name in MUTATE:
                pkt=seam
            raw,_,ok=b.invoke(model.entry,pkt,False)
            require(ok and json.loads(raw.splitlines()[1])["error"]=="computation_refused",name)
            model.guard.verify()
            errors[name]=dict(image=model.image,reply=digest(raw),packet=digest(pkt))
            if name in prior:
                require(all(prior[name][key]==errors[name][key] for key in ("reply","packet")),name)
    return errors


def run():
    start=now()
    record=read("span_bench")
    for file,sha in record["sources"].items():
        b.pin(HERE/file,sha)
    layout=v.compiler()
    with ExitStack() as stack:
        bridge=alternate(stack,record)
        tests=bounds(stack)
    traces=trace()
    failures=faults()
    files=(Path(__file__),*(HERE/k for k in ("span_bench.json","span_boundary.h","check_uniform24.py",
                "compact_probe.py","check_live_duplex.py","duplex_guest_plan.json")))
    return dict(scope="Native OP63 on both array suffixes. No new QEMU runs.",
                shared=bridge,edges=tests,layout=layout,traces=traces,errors=failures,
                sources={k.name:digest(k.read_bytes()) for k in files},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
