"""Bind cached operand programs to their original words on every forward pass.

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

import ctypes as c
import re

import compact_build as d
from compact_build import p,op,b,require,digest,replace,U32,PTR,HERE

# Positions 22 and 23 are dead through both matrix products. Certification
# initializes all twelve words of its own result at positions 12..23.
PREPARE="""        CM.cached[bank]=used;
        uint32_t tag=0x13579bdfU;
        for (unsigned k=0;k<used;++k) tag=(tag^visit.cache[k])*16777619U;
        CM.answer.values[22U+bank]=tag;"""


def checked(src,fault=None):
    src=replace(src,"        CM.cached[bank]=used;",PREPARE)
    src=replace(src,"    const uint32_t *cmd=(bank?CM.high.y:CM.key)+CM.occupied;",
                """    if (CM.occupied>CM_U || CM.cached[bank]>CM_U-CM.occupied ||
        lo>hi || hi>CM.occupied) return 0;
    uint32_t tag=0x13579bdfU;
    const uint32_t *cmd=(bank?CM.high.y:CM.key)+CM.occupied;""")
    src=replace(src,"            uint32_t op=cmd[pc++];",
                """            uint32_t op=cmd[pc++];
            tag=(tag^op)*16777619U;""")
    src=replace(src,"    return pc==limit;","    return pc==limit && tag==CM.answer.values[22U+bank];")
    src=replace(src,"    if (!cm_run_bank(0,t,iter)","""    if (CM.cut[0]>CM.cut[1] || CM.cut[1]>n) return 0;
    if (!cm_run_bank(0,t,iter)""")
    if fault in ("program","program2","stamp","cut","last","undo","scan"):
        marker="    for (unsigned k=0;k<12U;++k)"
        if fault=="undo":
            src=replace(src,"        uint32_t delta=*slot-before;",
                        "        uint32_t delta=*slot-before;\n        if (!p) *slot^=1U;")
        elif fault=="scan":
            src=replace(src,"            int ok=terms>0;","            t[0]^=1U;\n            int ok=terms>0;")
        else:
            change=dict(program="if (CM.cached[0]) CM.key[CM.occupied]^=1U<<21;",
                        program2="if (CM.cached[1]) CM.high.y[CM.occupied]^=1U<<21;",
                        stamp="CM.answer.values[22]^=1U;",cut="CM.cut[1]=n+1U;",
                        last="if (CM.cached[0]) CM.key[CM.occupied+CM.cached[0]-1U]^=CM_STOP;")[fault]
            src=replace(src,marker,"    "+change+"\n"+marker)
    return src


def core():
    return checked(d.core())


def compiler():
    initial=d.compiler()
    asm,reg=d.assembly(core())
    require(reg["symbols"]==initial["registry"]["symbols"] and
            "s63_leaf:" in asm and "cm_memory" in asm and "s63_leaf" in reg["frames"] and
            max(reg["frames"].values())<65536 and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Changed static or compiler contract")
    return dict(initial,registry=reg,unbound=initial["registry"]["source"])


class Native(d.Native):
    def __init__(self,stack,config=d.DEFAULT,fault=None,addr=None,probe=""):
        change=fault if fault in ("work","suffix","extra","diagnostic") else None
        src=op.math_services()+"\n#define S63_HOST\n"+checked(d.body(config,True,change),fault)+b.HOST+probe
        self.guard=None
        if addr is None:
            self.guard=p.Guard(d.POOL)
            addr=self.guard.addr
        self.unit=unit=stack.enter_context(p.MathUnit(src))
        size=unit.function("cm_attach",U32,PTR)(addr)
        require(addr and addr%8==0 and 0<size<=d.POOL,"Native storage")
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,bytes=size)
        self.count=unit.function("cm_count",U32,U32)
        self.entry=(unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32),
                    unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32))
