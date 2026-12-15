"""Compile bounded-sample transfer kernels and three clause representations.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: eliminate the indexed initial tape information and isolate clause storage from active matrix data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/transfer_build.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import functools
import re

import cavity_guard as cg
import cavity_stage as cs
from cavity_guard import cb,z,require,replace,digest,read,HERE,PTR,U32,MathUnit,DENSE,g,native

METHODS=tuple(f"{a}_{b}_{c}" for a in ("fused","split")
              for b in ("input","sign","cache") for c in (16,14))
PLANS=cb.PLANS
CLASSES=("input","sign","cache")
MODE="signed"
LABEL="static int16_t  g_cav_v[CAV_MAX_CLAUSES][3];"
SOFT="static int16_t  g_cav_soft[CAV_MAX_VARS];"
CAV_START="/* Optional V16 replacement."
CAV_END="#undef CV_READ"


def properties(method):
    require(method in METHODS,"Transfer method")
    a,b,c=method.split("_")
    cache=CLASSES.index(b)
    packed=int(c=="14")
    return dict(split=int(a=="split"),cache=cache,pack=packed,
                size=32976-3072*packed+(0,24576,40960)[cache])


def splice(s,first,last,repl):
    i=s.index(first)
    return s[:i]+repl+s[s.index(last,i):]


def engine(s,method,stage=False):
    opts=properties(method)
    defines="".join("#define TR_"+("BYTES" if k=="size" else k.upper())+" "+str(v)+"\n" for k,v in opts.items())
    if stage:
        defines+="static unsigned fault;\n"
    s=splice(s,CAV_START,"static inline int32_t cv_clip(",defines+(HERE/"transfer.h").read_text()+"\n")
    s=splice(s,"/* Sign bits suffice","/* Only the current word","")
    s=splice(s,"/* w->field holds","static inline int32_t cv_pair(","")
    s=splice(s,"        const int16_t *v=g_cav_v[j];","        int32_t p,q,r;",'''        TRClause clause=tr_read(w,j);
        const int16_t *v=clause.v;
        const int8_t *s=clause.s;
        TRMsg old=tr_get(w,j,bp,s);
        int32_t a=old.a,b=old.b,c=old.c;
        uint32_t dx=tr_take(tape,v[0],a);
        uint32_t dy=tr_take(tape,v[1],b);
        uint32_t dz=tr_take(tape,v[2],c);
        int32_t x=cv_tanh((int32_t)(w->field[v[0]]+dx));
        int32_t y=cv_tanh((int32_t)(w->field[v[1]]+dy));
        int32_t z=cv_tanh((int32_t)(w->field[v[2]]+dz));
''')
    s=replace(s,"            const int8_t *s=g_cav_s[j];\n","")
    s=replace(s,"int32_t sign=g_cav_bc[j];","int32_t sign=clause.bc;")
    s=splice(s,"        u[0]=(int16_t)p;","    }\n}\nstatic void cav_run_on_dirty_tape(",'''        tr_put(w,j,bp,s,p,q,r);
        tr_send(tape,w,v[0],p,dx);
        tr_send(tape,w,v[1],q,dy);
        tr_send(tape,w,v[2],r,dz);
''')
    start="    CVWork *w=cv_work();"
    s=replace(s,start,start+"\n    tr_prepare(w,m);")
    require(s.count("cav_count_unsat(m,w->best)")==2,"Counts")
    s=s.replace("cav_count_unsat(m,w->best)","tr_unsat(m,w->best,w)")
    s=replace(s,"cav_count_unsat(m,w->hard)","tr_unsat(m,w->hard,w)")
    s=replace(s,"            for (uint32_t j=0;j<3U*m;++j) w->u[j]=0;","            tr_clear(w,m);")
    s=replace(s,"w->field[i]=(uint32_t)h-(CV_OCCUPIED?tape[i]:0U);","w->field[i]=(uint32_t)h;")
    token="                if (bp) cv_sweep"
    s=replace(s,token,"                TR_SNAPSHOT(w,n,m,tape);\n"+token)
    s=replace(s,"(uint32_t)CV_READ(i)","w->field[i]")
    s=splice(s,"                for (uint32_t j=0;j<m;++j)\n                    for (unsigned a=0;a<3U;++a)",
             "                for (uint32_t i=0;i<n;++i) {","""                /* Always recount from the immutable packet. */
                for (uint32_t j=0;j<m;++j) {
                    TRClause r=tr_input(j);
                    TRMsg msg=tr_get(w,j,bp,r.s);
                    w->field[r.v[0]]+=(uint32_t)msg.a;
                    w->field[r.v[1]]+=(uint32_t)msg.b;
                    w->field[r.v[2]]+=(uint32_t)msg.c;
                }
""")
    s=splice(s,"            /* Independent of field offsets", "#endif","""            /* Remove the final messages without a tape baseline. */
            for (uint32_t j=0;j<m;++j) {
                TRClause r=tr_input(j);
                TRMsg msg=tr_get(w,j,bp,r.s);
                tape[r.v[0]]-=(uint32_t)msg.a;
                tape[r.v[1]]-=(uint32_t)msg.b;
                tape[r.v[2]]-=(uint32_t)msg.c;
            }
""")
    s=replace(s,"#undef CV_ADD\n#undef CV_READ","")
    if stage:
        s=replace(s,"        tr_send(tape,w,v[0],p,dx);",
                  "        if (fault!=14 || j) tr_send(tape,w,v[0],p,dx);")
        s=replace(s,"    uint32_t measured=tape[v]-before;",
                  """    if (fault==18) tape[v]^=1U;
    uint32_t measured=tape[v]-before;
    if (fault==18) tape[v]^=1U;""")
        s=replace(s,"                tape[r.v[0]]-=","                if (fault!=14 || j) tape[r.v[0]]-=")
    return s


def convert(s,method,stage=False):
    s=splice(s,LABEL,SOFT,"")
    a=s.index(CAV_START)
    b=s.index(CAV_END,a)+len(CAV_END)
    s=s[:a]+engine(s[a:b],method,stage)+s[b:]
    # OP4 has no product, so bind the aligned tail after the soft vector.
    token="    if (n_vars & 1U) cur += 2U; /* 4-byte align */"
    i=s.index(token,s.index(cb.END))+len(token)
    s=s[:i]+"\n    tr_body=cur;\n"+s[s.index("    uint32_t init_u = ",i):]
    # Keep degrees and pivot order in all six consumers. During projection
    # the bank is occupied, so these clients always decode the input directly.
    for name in cg.NAMES[1:]:
        i=s.index("static void run_op_"+name+"(")
        j=s.index("\n}",i)
        fn=s[i:j]
        head=fn.index("    const uint8_t *cur = pay +")
        mark=fn.index("\n",head)
        fn=fn[:mark]+"\n    tr_body=cur;"+fn[mark:]
        fn=splice(fn,"        g_cav_v[ci][0] = v0;","        g_k2_deg[v0]++;","")
        fn=replace(fn,"""        int16_t v0 = g_cav_v[ci][0], v1 = g_cav_v[ci][1], v2 = g_cav_v[ci][2];
        int8_t bc = g_cav_bc[ci];""","""        TRClause tr=tr_input(ci);
        int16_t v0=tr.v[0],v1=tr.v[1],v2=tr.v[2];
        int8_t bc=tr.bc;""")
        s=s[:i]+fn+s[j:]
    for index in ("ci","c"):
        for j in range(3):
            s=replace(s,f"g_cav_v[{index}][{j}]",f"tr_input({index}).v[{j}]")
        s=replace(s,f"g_cav_bc[{index}]",f"tr_input({index}).bc")
    require(all(k not in s for k in ("g_cav_v[","g_cav_s[","g_cav_bc[","CV_READ(","g_cav_base")),"Obsolete access")
    require(s.count("tr_body=cur;")==7,"Bound inputs")
    return s


@functools.lru_cache(maxsize=6)
def parent(plan,host):
    pins=read("check_cavity")["images"] if host else read("cavity_guest_plan")["layouts"]
    s=cg.source(plan,MODE,host)
    require(digest(s.encode())==pins[plan]["source"],"Parent")
    return s


def source(plan,method,host=False):
    return convert(parent(plan,host),method)


def layout(plan,method):
    result=z.assembly(source(plan,method))
    old=read("cavity_guest_plan")["layouts"][plan]
    expected=dict(old["symbols"])
    for name in ("g_cav_v","g_cav_s","g_cav_bc"):
        del expected[name]
    expected["tr_body"]=4
    require(result["symbols"]==expected and old["static_bytes"]-result["static_bytes"]==40956,"Storage")
    return result


class Candidate(cg.Candidate):
    def __init__(self,stack,plan,method):
        self.unit=u=stack.enter_context(MathUnit(source(plan,method,True)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),u.function("poison",None,U32))
        self.done=u.function("basis_committed",U32)
        require(u.function("basis_size",U32)()==(9715680 if plan==DENSE else z.size(plan)),"Layout")


if __name__=="__main__":
    print(layout(DENSE,METHODS[0])["static_bytes"])
