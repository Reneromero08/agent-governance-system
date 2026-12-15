"""Require complete score tables, transitions and byte replies on W561 controls.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: falsify the projected cost formula and assignment order at every strategy boundary
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exhaustive within each tested small residual space
CARRIER: catalytic_tape
GEOMETRY: two full host preimages per run, one guest parity preimage word
TAPE-NATIVE LOOP: compare hostile dirty arrays, checked readbacks, full proofs and deliberate omissions
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_walsh.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct

import check_flip as controls
import walsh_search as ws
from walsh_search import require,build,op,search,digest,HERE,cases,data,host,observe

PANEL=json.loads((HERE/"walsh_search.json").read_bytes())
EDGE=json.loads((HERE/"check_flip.json").read_bytes())


def compare(name,pkt,refs,methods,checker):
    ref=observe(refs,pkt)
    verdict=checker.verify(pkt,ref[0])
    require(cases.verify(pkt,ref[0])==verdict,"Proof failure")
    modes={}
    for method,(fn,observer) in methods.items():
        candidate=observe(observer,pkt)
        raw=host.Prepared(pkt,checker).invoke(fn,True)[0]
        require(ref[:3]==candidate[:3] and raw==ref[0],"Changed solution "+name+" "+method)
        modes[method]=candidate[3]
    require((modes["packed"]==3)==(modes["scalar"]==3),"Table mismatch")
    k=struct.unpack_from("<I",pkt,72)[0]-verdict["rank"]
    if modes["packed"]==3:
        require(0<=k<=12,"Invalid table dimension")
    return dict(name=name,packet=digest(pkt),reply=digest(ref[0]),trace=ref[1],steps=ref[2],
                mode=modes["packed"],k=k,**verdict)


def edge_controls(refs,methods,checker):
    samples={}
    tables=entries=0
    trace=hashlib.sha256()
    for i,(name,body) in enumerate(controls.edges()):
        row=compare(name,op.packet(56,body,0x56ee12,name),refs,methods,checker)
        if row["mode"]==3:
            tables+=1
            entries+=1<<row["k"]
        trace.update(bytes.fromhex(row["packet"]+row["reply"]+row["trace"]))
        if name in EDGE["controls"]:
            samples[name]=row
    require(i+1==EDGE["positive"] and trace.hexdigest()==EDGE["trace_and_reply_aggregate"],"Control trace")
    return dict(cases=i+1,tables=tables,entries=entries,aggregate=trace.hexdigest(),samples=samples)


def run():
    with ExitStack() as stack:
        checker=host.Checker(stack)
        refs=search.compile_host(stack,"r2",True)[:2]
        methods={}
        for method in build.METHODS:
            fn,_,image=build.compile_host(stack,method)
            sibling,read,obs=build.compile_host(stack,method,True)
            require(build.preflight(method)==PANEL["layouts"][method] and
                    all(PANEL["images"][method][k]==v for k,v in image.items()),"Rebuild")
            if method==PANEL["winner"]:
                require(PANEL["images"][method]["instrumented"]==obs,"Observer drift")
            methods[method]=(fn,(sibling,read))
        edges=edge_controls(refs,methods,checker)
        more=[]
        arbitrary=0
        for i,(name,body) in enumerate(data.boundaries()):
            pkt=op.packet(56,body,0x56bafb+i,name)
            row=compare(name,pkt,refs,methods,checker)
            require(row["rank"]==row["rows"]==220 and row["k"]==(i//3 if i<42 else 12),"Wrong rank")
            more.append(row)
            reference=controls.arbitrary(pkt).invoke(refs[0],True)[0]
            for fn,_ in methods.values():
                require(controls.arbitrary(pkt).invoke(fn,True)[0]==reference,"Unseeded discrepancy")
            arbitrary+=1
        require(more[-1]["mode"]==3 and more[-1]["hybrid"]==6000 and more[-1]["status"]=="UNKNOWN"
                and more[-1]["steps"]==1500+6000+4096,"Restart control")
        require(set(range(1,13))<={r["k"] for r in more if r["mode"]==3},"Free variable dimensions")
        bad=0
        for body in controls.invalid():
            pkt=op.packet(56,body,457,"reject")
            golden=observe(refs,pkt,False)
            for fn,obs in methods.values():
                require(observe(obs,pkt,False)==golden and op.Call(pkt).invoke(fn,False)[0]==golden[0],"Refusal")
            bad+=1
        defects={}
        for fault in ("coefficient","switch"):
            body=data.regular(0x56d001,31,12) if fault=="coefficient" else dict(controls.edges())["forced4"]
            pkt=op.packet(56,body,655,"defect")
            method=PANEL["winner"]
            fn,_,image=build.compile_host(stack,method,defect=fault)
            build.base.build.compile_unit(build.plugin(method,defect=fault))
            for job in (op.Call(pkt),controls.arbitrary(pkt)):
                wire=job.invoke(fn,False)[0]
                msg=json.loads(wire.splitlines()[1])
                require(msg["rejected"] and msg["reject_reason"]=="transition_check_failed"
                        and msg["tape_restored_exact"] is True,"Silent mutation")
            defects[fault]=image
        table=[r for r in more if r["mode"]==3]
    pins=(Path(__file__),HERE/"walsh_search.json",HERE/"check_flip.json")
    return dict(scope="Native controls with all scores recomputed by scalar back-substitution in observer builds.",
                edges=edges,extra=more,malformed=bad,arbitrary=arbitrary,faults=defects,
                tables=edges["tables"]+len(table),entries=edges["entries"]+sum(1<<r["k"] for r in table),
                sources={p.name:digest(p.read_bytes()) for p in pins})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
