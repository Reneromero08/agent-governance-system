"""Generate a bidirectional pair program within the pinned OP63 bank.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_duplex.py
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import ctypes as c
import json
import re
import compact_checked as old
from compact_checked import d,b,p,op,require,digest,replace,U32,PTR,HERE

TEST=json.loads((HERE/"check_compact.json").read_bytes())
AUTO=1
FORCE=2
DEFAULT=AUTO
WIDTH=8
CURSOR=r"""
#define DU_CURSOR(k) CM.reverse[(k)>>1][(k)&1U]
enum { CM_MARK,CM_COUNT,CM_LINK,DU_LINK,CM_FORWARD,CM_INVERSE };
"""
EMIT=r"""    if (mode==DU_LINK) {
        if (target<v->lo || target-v->lo>=4096U) return -1;
        unsigned k=--DU_CURSOR(target-v->lo);
        if (k>=v->hi) return -1;
        CM.high.y[k]=src|((uint32_t)(uint8_t)weight<<21);
        return 1;
    }
"""
RUN=r"""    if (bound==UINT32_MAX || !cm_index(n,bound,meta)) return -1;
    int fast=du_select(n,meta[0]);
    if (fast<0) return -1;
    for (unsigned k=0;k<12U;++k) {
        if (fast?!du_step(t,k):!cm_step(n,t,k)) return -2;
    }
    if (fast && !du_release(n)) return -2;
    CM.hint[0]=(unsigned)fast; CM.hint[1]=CM.answer.values[18];
"""
CAPTURE=r"""
static int32_t du_test_raw[CM_U];
static uint32_t du_test_id[CM_U];
#define DU_CAPTURE(k,v) (du_test_raw[k]=(v))
"""
DUMP=r"""    if (CM.answer.values[21]==DU_STAGE) {
        unsigned spills=0;
        for (unsigned k=0;k<count;++k) {
            int32_t x=du_value(CM.key[k]);
            spills+=x< -32767 || x>32767;
            rows[k*3]=(int32_t)du_test_id[k];
            rows[k*3+1]=x;
            rows[k*3+2]=initial?0:du_test_raw[k];
        }
        return (int)spills;
    }
"""
PROBE_PLAN=r"""    for (unsigned i=0;i<n;++i)
        for (unsigned k=CM.row[i];k<CM.row[i+1U];++k)
            du_test_id[k]=pp_id(n,i,cm_col(k));
    return du_select(n,meta[0])>=0;"""


def instrument(probe):
    require(probe==(HERE/"compact_probe.h").read_text(),"Unexpected instrumentation")
    probe=replace(probe,"    return cm_prepare(n);",PROBE_PLAN)
    check="    if (count!=CM.occupied || CM.row[n]!=count) return -1;\n"
    probe=replace(probe,check,check+DUMP)
    probe=replace(probe,"return cm_step(n,t,k);","return CM.answer.values[21]==DU_STAGE?du_step(t,k):cm_step(n,t,k);")
    return replace(probe,"    sp_unpack(CM.lit,m);",
                   "    if (CM.answer.values[21]==DU_STAGE && !du_release(n)) return -1;\n    sp_unpack(CM.lit,m);")


def seed_code(src,width):
    require(width in (0,8,9),"Unsupported generator digits")
    if not width:
        return src
    marker="static inline int cm_unroll("
    text=f"#define DU_WIDTH {width}U\n"+(HERE/"duplex_seed.h").read_text()+"\n"
    src=replace(src,marker,text+marker)
    src=replace(src,"cm_unroll(unsigned n,unsigned i,CmMarks *m,unsigned *pos)",
                    "cm_unroll(unsigned n,unsigned i,CmMarks *m,unsigned *pos,int jump)")
    src=replace(src,"                CM.key[p]=j|((uint32_t)pp_initial(pp_id(n,i,j))<<16);",
                """                unsigned rank=pp_id(n,i,j);
                int32_t x=jump?du_seed(rank):pp_initial(rank);
                CM.key[p]=j|((uint32_t)x<<16);""")
    src=replace(src,"    unsigned count=0,entries=0;","""    int jump=bound>=4096U;
    if (jump) du_seed_table();
    uint32_t seed_tag=jump?du_seed_tag():0U;
    unsigned count=0,entries=0;""")
    src=replace(src,"    return count<=entries && entries%6U==0U;",
                "    return (!jump || seed_tag==du_seed_tag()) && count<=entries && entries%6U==0U;")
    return replace(src,"cm_unroll(n,i,&marks,&count)","cm_unroll(n,i,&marks,&count,jump)")


def generate(base,policy=DEFAULT,probe=False,width=WIDTH):
    require(policy in (0,AUTO,FORCE,3),"Policy")
    src=replace(base,"enum { CM_MARK,CM_COUNT,CM_LINK,CM_FORWARD,CM_INVERSE };",CURSOR)
    src=replace(src,"    if (mode==CM_LINK) {",EMIT+"    if (mode==CM_LINK) {")
    src=replace(src,"(mode==CM_COUNT || mode==CM_FORWARD)","(mode==CM_COUNT || mode==DU_LINK || mode==CM_FORWARD)")
    unroll=d.section(src,"static inline int cm_unroll(","static inline int cm_face(")
    init=d.section(unroll,"                CM.key[p]=j|","            }\n")
    unroll=replace(unroll,"int cm_unroll(","int du_unroll(")
    unroll=replace(unroll,"unsigned *pos)","unsigned *pos,uint32_t *state)")
    unroll=replace(unroll,init,"""                *state+=(2U*p+1U)*CM.key[p];
                int32_t x=(int32_t)(CM.key[p]<<2)>>2;
                CM.key[p]=j;
                if (!cm_put(p,x)) return 0;
""")
    mask=CAPTURE if probe else "\n#define DU_CAPTURE(k,v) ((void)0)\n"
    code=unroll+mask+f"#define DU_POLICY {policy}\n"+(HERE/"duplex_power.h").read_text()+"\n"
    marker="static int cm_complete("
    src=replace(src,marker,code+marker)
    span=d.section(src,"    if (bound==UINT32_MAX || !cm_index(n,bound,meta) || !cm_prepare(n))","    /* No product")
    src=replace(src,span,RUN)
    return seed_code(src,width)


def core(policy=DEFAULT,width=WIDTH):
    base=old.core()
    require(digest(base.encode())==TEST["layout"]["registry"]["source"],"Changed 32-bit control")
    return generate(base,policy,width=width)


def compiler(policy=DEFAULT,width=WIDTH):
    base=TEST["layout"]
    asm,reg=d.assembly(core(policy,width))
    require(reg["symbols"]==base["registry"]["symbols"] and
            "s63_leaf:" in asm and "cm_memory" in asm and "s63_leaf" in reg["frames"] and
            max(reg["frames"].values())<65536 and
            not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Compiler contract")
    require(digest(d.legacy().encode())==base["legacy"]["source"],"Legacy drift")
    return dict(registry=reg,legacy=base["legacy"]["source"],pointer=4,static_delta=reg["static"]-base["registry"]["static"])


def source(policy,config,fault,probe,width):
    change=fault if fault in ("work","suffix","extra","diagnostic") else None
    base=old.checked(d.body(config,True,change))
    if config==d.DEFAULT and not change:
        ref=op.math_services()+"\n#define S63_HOST\n"+base+b.HOST
        require(digest(ref.encode())==TEST["alternating"]["images"]["main"]["source"],"Host drift")
    src=generate(base,policy,bool(probe),width)
    if fault and not change:
        src=inject(src,fault)
    code=op.math_services()+"\n#define S63_HOST\n"+src+b.HOST
    code+="\nunsigned du_path(void) { return CM.hint[0]; }\n"
    code+="\nunsigned du_reason(void) { return CM.hint[1]; }\n"
    if probe:
        code+=instrument(probe)+"\nunsigned du_selected(void) { return CM.answer.values[21]==DU_STAGE; }\n"
    return code


def inject(src,name):
    if name in ("program","stamp","role","bounds","input","input_end","pair_target","row_edge"):
        marker="    if (fast<0) return -1;"
        change={
            "program":"CM.high.y[0]^=1U<<21;",
            "stamp":"CM.answer.values[22]^=1U;",
            "role":"CM.answer.values[23]^=1U;",
            "bounds":"CM.cut[0]=CM_U+1U;",
            "pair_target":"CM.high.y[0]|=CM_SRC;",
            "row_edge":"CM.high.y[0]^=CM_STOP;",
        }
        if name in change:
            return replace(src,marker,marker+"\n    if (fast) { "+change[name]+" }")
        if name=="input":
            return replace(src,"        if (fast?!du_step","        if (fast && k==4U) CM.key[0]^=1U;\n        if (fast?!du_step")
        return replace(src,"    if (fast && !du_release(n))","    if (fast) CM.key[0]^=1U;\n    if (fast && !du_release(n))")
    if name in ("pair_undo","raw","delta","bad_column","unmatched","forward","row_undo","jump"):
        a,z={
            "pair_undo":("            if (slot[0]!=left", "            slot[1]^=1U;\n            if (slot[0]!=left"),
            "raw":("            ++pairs;\n        } else {","            CM.key[p]^=1U;\n            ++pairs;\n        } else {"),
            "delta":("            if (x!=((w*", "            x^=1U;\n            if (x!=((w*"),
            "bad_column":("    uint32_t columns=DU_TAG;","    CM.key[0]^=1U;\n    uint32_t columns=DU_TAG;"),
            "unmatched":("                    symmetry-=edge;","                    symmetry-=edge+1U;"),
            "forward":("            slot[0]+=", "            slot[0]^=1U;\n            slot[0]+="),
            "row_undo":("            if (*slot!=before) { *slot=before; return 0; }",
                        "            *slot^=1U;\n            if (*slot!=before) { *slot=before; return 0; }"),
            "jump":("    uint32_t seed_tag=jump?du_seed_tag():0U;",
                    "    uint32_t seed_tag=jump?du_seed_tag():0U;\n    if (jump) CM.reverse[1][1]^=1U;"),
        }[name]
        return replace(src,a,z)
    if name=="paired_skip":
        src=replace(src,"            slot[0]+=(uint32_t)((w*du_value(b))>>5);","            slot[0]+=0U;")
        return replace(src,"            slot[0]-=(uint32_t)((w*du_value(CM.key[q]))>>5);","            slot[0]-=0U;")
    if name=="old_stamp":
        return replace(src,"    if (fast<0) return -1;","    if (fast<0) return -1;\n    if (!fast) CM.answer.values[22]^=1U;")
    raise ValueError(name)


class Native(d.Native):
    def __init__(self,stack,config=d.DEFAULT,fault=None,addr=None,probe="",policy=DEFAULT,width=WIDTH):
        code=source(policy,config,fault,probe,width)
        self.guard=None
        if addr is None:
            self.guard=p.Guard(d.POOL)
            addr=self.guard.addr
        self.unit=unit=stack.enter_context(p.MathUnit(code))
        size=unit.function("cm_attach",U32,PTR)(addr)
        require(addr and addr%8==0 and size==TEST["alternating"]["images"]["main"]["bytes"],"Native storage")
        self.image=dict(source=unit.source_sha256,assembly=unit.assembly_sha256,bytes=size)
        self.count=unit.function("cm_count",U32,U32)
        self.path=unit.function("du_path",U32)
        self.reason=unit.function("du_reason",U32)
        self.entry=(unit.function("host_scale",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR,U32),
                    unit.function("v11_external_route_ok",c.c_int,U32,PTR,U32))
