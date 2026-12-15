"""Interleave both owners of one shared bank and test reversal failures.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_compact.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

from contextlib import ExitStack
import json
from pathlib import Path
import resource
from time import perf_counter_ns as now

import compact_checked as checked
import compact_probe as probe
import check_phase as phase
import check_scale_guest as g
from compact_checked import b,d,digest,require,HERE,op,p

OLD_PHASE=json.loads((HERE/"check_phase.json").read_bytes())
FAULTS=(*g.FAULTS,"program","program2","stamp","cut","last","undo","scan")


def interleave():
    with ExitStack() as stack:
        old,addr,legacy=d.host_legacy(stack)
        caller=checked.Native(stack,addr=addr)
        neg=checked.Native(stack)
        require(caller.image==neg.image,"Inconsistent object")
        chosen={}
        answers=[]
        specs=list(g.samples())
        k2=list(phase.plan())
        require(len(specs)==23 and len(k2)==39,"Coverage")
        old[2](0x9d)
        for i,(job,saved) in enumerate(zip(k2,OLD_PHASE["rows"],strict=True)):
            ix=i if i<len(specs) else i%7
            ref=specs[ix][0]
            known=d.PRIOR["cases"][ix]
            pkt=g.packet(ref)
            wire,ns,allowed=b.invoke(caller.entry,pkt)
            record=g.proof.verify(pkt,wire)
            stats=caller.stats()
            used,count,bound=ref["meta"]
            require(allowed and digest(pkt)==known["packet"] and digest(wire)==known["frame"]
                    and record==known["result"] and stats[0]==count and stats[3]+stats[4]<=used
                    and count<=2*bound//3+3*ref["m"],"Different OP63 outcome")
            if ref["n"]==16641:
                chosen[json.loads(wire.splitlines()[1])["status"]]=(pkt,wire)
            category,code,seed,body,bus,unseeded,hard=job
            before=op.packet(code,body,seed,"phase"+str(seed))
            case=d.phase.Job(before,bus,unseeded)
            result,legacy_ns=case.invoke(old)
            require(phase.verify(code,body,result[0],hard)==saved["report"] and saved["category"]==category,
                    "Numerical report")
            order=("packet","reply","primary","diag")
            require([digest(x) for x in (before,*result)]==[saved[k] for k in order],"Legacy state changed")
            answers.append(dict(case=ix,packet=digest(pkt),frame=digest(wire),counters=stats,
                                legacy=code,legacy_packet=saved["packet"],legacy_reply=saved["reply"],
                                ns=[ns,legacy_ns]))
        bad=[]
        for code,body in phase.bad_packets():
            require(old[1](code,body,len(body))==0,"Legacy malformed")
            bad.append([code,digest(body)])
        require(bad==OLD_PHASE["malformed"],"Missing malformed legacy job")
        negative=g.check_negative(neg.entry,chosen)
        neg.guard.verify()
        require(negative==d.PRIOR["negative"],"Negative control changed")
        return dict(images=dict(legacy=legacy,main=caller.image),rows=answers,legacy_invalid=len(bad),
                    negative=negative)


def recovery():
    short=b.packet(4001,p.fixture(4001,4001,123,"random"),123)
    large=g.packet(list(g.samples())[-1][0])
    faults={}
    for name in FAULTS:
        with ExitStack() as stack:
            config=probe.STREAM if name=="scan" else d.DEFAULT
            test=checked.Native(stack,config,fault=name)
            pkt=large if name=="program2" else short
            wire,ns,allowed=b.invoke(test.entry,pkt,False)
            require(allowed and json.loads(wire.splitlines()[1])["error"]=="computation_refused",name)
            if name in g.FAULTS:
                require(digest(wire)==d.PRIOR["faults"][name]["frame"],"Original refusal")
            faults[name]=dict(packet=digest(pkt),frame=digest(wire),image=test.image,counters=test.stats(),ns=ns)
    return faults


def run():
    before=now()
    layout=checked.compiler()
    middle=now()
    alternate=interleave()
    end=now()
    arithmetic=probe.run()
    faults=recovery()
    files=(Path(__file__),*(HERE/n for n in ("compact_checked.py","compact_probe.h","compact_probe.py",
        "check_phase.py","check_phase.json","native_phase.py","power_pairs.py","sparse_solver.py",
        "compact_search.json","check_scale_guest.py")))
    return dict(scope="One shared native address. 32-bit assembly preflight only. No linked or booted candidate.",
                layout=layout,alternating=alternate,probe=arithmetic,faults=faults,
                sources={f.name:digest(f.read_bytes()) for f in files},ns=[middle-before,end-middle,now()-end],
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),sort_keys=True))
