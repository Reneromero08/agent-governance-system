"""Exercise the one-byte raw suffix on top of the S631 span compiler.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: prove a short program fits under the stated degree and row limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/bound19.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from time import perf_counter_ns as now

import span24 as v
from span24 import require,b,d,f,u,tune,bench,digest,HERE,replace,U32
import compact_probe as probe
from research import read


def change(source):
    source=replace(source,"3U*pc+2U*ordinary<=4U*(2U*CM_U-count)","3U*pc+ordinary<=4U*(2U*CM_U-count)")
    marker="static int u24_step("
    block=d.section(source,marker,"static int u24_advance(")
    require(block.count("du_term(")==2,"Direct and reverse")
    out=block.replace("du_term(","b19_term(")
    out=replace(out,"    uint64_t total=0;","    uint64_t total=0;\n    unsigned escapes=0,next=0;")
    out=replace(out,"            du_write(p,out+2U*ng++,y);",
                "            if (!b19_put(p,out+ng++,y,&escapes)) return 0;")
    out=replace(out,"        int32_t raw=role?du_value(CM.key[p]):du_read(p,out+2U*ng++);",
                """        int32_t raw=du_value(CM.key[p]);
        if (!role && !b19_get(p,out+ng++,&raw,&next,escapes)) return 0;""")
    out=replace(out,"return !raw_sum && ng==ordinary;","return !raw_sum && ng==ordinary && next==escapes;")
    return replace(source,block,(HERE/"bound19.h").read_text()+"\n"+out)


def inequalities():
    # Upper bounds with integer-only arithmetic. sqrt(L) < 1049.
    cap,L,m,deg,width=1500000,1099846,33282,29,4096
    require(1049**2>L and 65536*2+1049<133000
            and 65536*(32768+1+1049)+32768*1049<133000*32768,"Vector bound")
    require(deg*85*1024//32<=262143,"Initial seed bound")
    yn=deg*(85*133000+32*1049)
    escaped=yn**2//(32*262144)**2
    require(escaped<=2048,"Escape area")
    # P >= max(0,2U-E-6m) and I=E-P. Both envelopes below
    # have their maxima at the join of the two affine pieces.
    output=11*cap//2+15*m
    prefix=5*cap+12*m
    require(output<=8*L and max(prefix+3,4*L)+4*deg*width<=8*L,"Space inequality")
    return dict(escapes=escaped,initial=deg*85*1024//32,normalized_norm=133000,
                bank=8*L,prefix=prefix,staging=4*deg*width,total=output,free=8*L-output)

def controls():
    with ExitStack() as stack:
        text=(HERE/"bound19_test.h").read_text()
        checker=v.Native(stack,change=lambda src:change(src)+"\n"+text)
        require(checker.unit.function("b19_exhaustive",U32)()==1,"Exact round trips")
        checker.guard.verify()
        stream,image=f.p.build(stack,"stream")
        test=probe.Probe(stack,d.DEFAULT,partial(v.Native,policy=f.FORCE,eager=1,change=change))
        rows=[]
        cases=[("spill",8,probe.np.asarray([(1,2,3),(1,4,5)],dtype="<i2"))]
        cases.extend(("groups"+str(k),16641,tune.grouped(k,0x536a5901)) for k in (8,48,96,256))
        for label,n,inputs in cases:
            entry=probe.formula(test,stream,label,n,inputs)
            require(test.job.unit.function("u24_test_mag",U32)() in (51,85),"Unpacked trace")
            count,pc,ordinary,pairs,single=entry["counters"]
            require(2*pairs+ordinary==count and pc+pairs==entry["meta"][0]
                    and 4*count+3*pc+ordinary<=8749230,"Geometry")
            entry.pop("elapsed_ns")
            rows.append(entry)
        return dict(rows=rows,codec=checker.image,probe=test.job.image,generator=image,
                    signed_input=1<<19,signed_raw=1<<25)


def compare():
    from span_bench import jobs
    data=read("span_bench")
    with ExitStack() as stack:
        ordinary=v.Native(stack)
        limited=v.Native(stack,change=change)
        require(ordinary.image==data["images"]["span"],"Baseline")
        methods=(ordinary,limited)
        rows=[]
        for i,(pkt,control) in enumerate(zip(jobs(),data["rows"],strict=True)):
            if not control["span"][1]:
                continue
            times=[[],[]]
            for order in ((0,1),(1,0),(1,0),(0,1)):
                for j in order:
                    wire,proof,t=tune.search.sample(methods[j].entry,pkt)
                    require(proof==control["proof"] and digest(wire)==control["frame"]
                            and v.schedule(methods[j])==control["span"],"Different response")
                    times[j].append(t)
            count,pc,h=control["span"][2:5]
            rows.append(dict(case=control["case"],packet=digest(pkt),frame=digest(wire),
                             peak_command_and_state=4*count+3*pc+h,saved=h,ns=times))
    require(len(rows)==7,"Packed comparisons")
    return dict(images=[r.image for r in methods],rows=rows,summary=metrics(rows))


def metrics(rows):
    from statistics import median
    def ratio(parts):
        return [sum(x["ns"][0][i]["verified"] for x in parts)/sum(x["ns"][1][i]["verified"] for x in parts)
                for i in range(4)]
    return dict(batch=ratio(rows),median=median(ratio(rows)),per_job=[median(ratio([r])) for r in rows])


def run():
    import resource
    start=now()
    limits=inequalities()
    asm,info=d.assembly(change(v.core()))
    require(info["symbols"]==f.TEST["layout"]["registry"]["symbols"] and
            "s63_leaf:" in asm and "cm_memory" in asm and "s63_leaf" in info["frames"] and
            max(info["frames"].values())<65536,"Gate")
    test=controls()
    study=compare()
    files=(Path(__file__),*(HERE/k for k in ("bound19.h","bound19_test.h","span_bench.json",
           "span24.h","span24.py","compact_probe.py")))
    return dict(scope="One-byte suffix, native host and unlinked compiler only. No default change.",
                proof=limits,layout=info,traces=test,comparison=study,sources={p.name:digest(p.read_bytes()) for p in files},
                elapsed_ns=now()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
