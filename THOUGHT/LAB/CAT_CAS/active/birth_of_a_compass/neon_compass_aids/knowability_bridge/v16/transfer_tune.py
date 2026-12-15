"""Specialize the clause decoder and retest the compact and fast transfers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: keep the raw-input sum check while removing redundant signed triple decoding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_tune.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from contextlib import ExitStack
import ctypes as c
import json
import resource
from time import perf_counter_ns as now

import transfer_search as prior
from transfer_search import leaf,panel,require,read,digest,HERE,z
from transfer_build import cg,cb,native,MathUnit,PTR,U32,DENSE,replace
import transfer_build as tr

BASE=("fused_input_14","fused_input_16","fused_sign_16","fused_cache_16")
STYLES=("plain","unroll","inline","disjoint")
KEYS=tuple(f"{method}.{style}" for method in BASE for style in STYLES)
SEED=0x3af014f3
TRAIN=((57,249,13,10,4),(139,651,18,25,4),(281,1164,26,24,6),(500,2383,19,23,4))
HELD=((41,213,9,17,4),(183,711,18,20,4),(314,1562,26,24,6),
      (428,2136,24,29,4),(520,3170,16,16,6),(600,4087,40,44,4))


def settings(key):
    require(key in KEYS,"Transfer specialization")
    return key.split(".")


def size(key):
    return tr.properties(settings(key)[0])["size"]


def unroll(s,token,step):
    old=cb.section(s,token,"    }\n    r.bc=")+"    }\n"
    body=old.split("{\n",1)[1].rsplit("    }\n",1)[0]
    expanded=[]
    for i in range(3):
        clause=body.replace("[a]","["+str(i)+"]")
        if step:
            clause=clause.replace("p[0]","p["+str(2*i)+"]").replace("p[1]","p["+str(2*i+1)+"]")
        expanded.append("    {\n"+clause+"    }\n")
    return replace(s,old,"".join(expanded))


def specialize(s,style):
    if style=="plain":
        return s
    s=unroll(s,"    for (unsigned a=0;a<3U;++a,p+=2) {",True)
    s=unroll(s,"    for (unsigned a=0;a<3U;++a) {\n        uint16_t x=w->bits",False)
    # A signed input has been range checked. These masks implement abs
    # and the sign on the same x86 target as the Q12 shifts.
    require(s.count("((l>0?l:-l)-1)")==3 and s.count("=l>0?1:-1;")==3,"Literals")
    s=s.replace("((l>0?l:-l)-1)","(((l^(l>>31))-(l>>31))-1)").replace("=l>0?1:-1;","=(int8_t)((l>>31)|1);")
    if style=="unroll":
        return s
    for name in ("TRClause tr_input","TRClause tr_read","uint32_t tr_unsat",
                 "TRMsg tr_get","void tr_put","void cv_sweep"):
        token="static inline "+name+"("
        s=replace(s,token,"static inline __attribute__((always_inline)) "+name+"(")
    if style=="inline":
        return s
    require(style=="disjoint","Policy")
    # Tapes and the workspace are distinct by construction in the harness
    # and the guest. Keep the address proof independent of the transfer.
    return replace(s,"cv_sweep(volatile uint32_t *tape,CVWork *w,",
                   "cv_sweep(volatile uint32_t *restrict tape,CVWork *restrict w,")


def source(plan,key,host=False):
    method,style=settings(key)
    return specialize(tr.source(plan,method,host),style)


def layout(plan,key):
    result=z.assembly(source(plan,key))
    old=read("cavity_guest_plan")["layouts"][plan]
    expected=dict(old["symbols"])
    for name in ("g_cav_v","g_cav_s","g_cav_bc"):
        del expected[name]
    expected["tr_body"]=4
    require(result["symbols"]==expected and old["static_bytes"]-result["static_bytes"]==40956,"Storage")
    return result


class Candidate(cg.Candidate):
    def __init__(self,stack,plan,key):
        self.unit=u=stack.enter_context(MathUnit(source(plan,key,True)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),u.function("poison",None,U32))
        self.done=u.function("basis_committed",U32)
        require(u.function("basis_size",U32)()==(9715680 if plan==DENSE else z.size(plan)),"Layout")


class Leaf:
    def __init__(self,stack,key,observer=""):
        method,style=settings(key)
        u=stack.enter_context(MathUnit(specialize(leaf.unit(method,observer),style)))
        self.fn=u.function("run",U32,PTR,PTR,PTR,*([U32]*7),PTR,PTR,U32)
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.size=u.function("roundtrip",U32)()
        require(self.size==size(key) and u.function("exhaustive",U32)()==0,"Unroll")


def choose(training):
    scores=panel.stats(training)
    def pick(keys):
        score=lambda k:scores[k]["checked"]["median"]
        best=max(score(k) for k in keys)
        # At most three percent of measured speed for a smaller workspace.
        return min((k for k in keys if score(k)>=best*0.97),key=lambda k:(size(k),-score(k)))
    return dict(speed=pick(KEYS),compact=pick([k for k in KEYS if size(k)==min(map(size,KEYS))]))


def selected():
    prior.selected()
    obj=read("transfer_tune")
    require(obj["selected"]==choose(obj["training"]) and obj["summary"]==panel.stats(obj["held"]),"Policy")
    for k,v in obj["sources"].items():
        z.build.pin(HERE/k,v)
    return obj["selected"]


def run():
    start=now()
    previous=prior.selected()
    engines,build={},{}
    with ExitStack() as stack:
        for k in (leaf.R2,leaf.OFFSET,*KEYS):
            begin=now()
            e=Leaf(stack,k) if k in KEYS else leaf.Leaf(stack,k)
            engines[k]=e
            build[k]=dict(**e.info,ns=now()-begin)
        training=panel.panel(TRAIN,SEED,engines,4)
        picked=choose(training)
        keys=dict.fromkeys([leaf.R2,leaf.OFFSET,*(v+".plain" for v in previous.values()),*picked.values()])
        held=panel.panel(HELD,SEED+100,{k:engines[k] for k in keys},6)
    files=("transfer_search.json","transfer_tune.py","transfer_build.py","transfer.h")
    return dict(training=training,training_summary=panel.stats(training),selected=picked,held=held,
                summary=panel.stats(held),build=build,elapsed_ns=now()-start,
                max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                sources={k:digest((HERE/k).read_bytes()) for k in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
