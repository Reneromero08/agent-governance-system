"""Isolate the exact generated C loop for matched controls and state inspection.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: inspect solver state at every sweep boundary under arbitrary tape substitutions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: read physical word differences to steer the next field, invert every message and check the original tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_transfer_steps.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c

import transfer_build as tr
import cavity_leaf as old
from transfer_build import cb,cg,MathUnit,PTR,U32,DENSE,require,replace,digest

OFFSET="offset"
R2="r2"
SNAP=r"""
#define TR_SNAPSHOT(w,n,m,p) do { \
    const unsigned char *a=(const unsigned char *)(w); \
    for (unsigned i=0;i<sizeof(*(w));i+=4) \
        PUT((uint32_t)a[i]|((uint32_t)a[i+1]<<8)|((uint32_t)a[i+2]<<16)|((uint32_t)a[i+3]<<24)); \
    PUT(cv_error); \
} while (0)
"""
TRACE=replace(old.OBSERVE.replace("(t,b,s,n,m,w,p)", "(t,phase,number,n,m,w,p)").replace(
    "PUT(b); PUT(s);","PUT(phase); PUT(number);"),"    for (unsigned a=0;a<3U*m;++a) PUT(w->u[a]);",r"""    for (unsigned i=0;i<m;++i) { \
        TRClause r=tr_input(i); TRMsg u=tr_get(w,i,phase,r.s); PUT(u.a); PUT(u.b); PUT(u.c); \
    }""")
PACK=r"""
uint32_t roundtrip(void) {
    int8_t s[3]={1,-1,1};
    CVWork *w=cv_work();
    tr_clear(w,8);
    for (unsigned bp=0;bp<2;++bp) {
        for (int x=bp?0:-8192;x<=(bp?16383:8191);++x) {
            for (unsigned j=0;j<8;++j) {
                int p=bp?((x+71*(int)j)&16383):(((x+8192+71*(int)j)&16383)-8192);
                tr_put(w,j,bp,s,p,bp?-p:p,p);
            }
            for (unsigned j=0;j<8;++j) {
                TRMsg u=tr_get(w,j,bp,s);
                int p=bp?((x+71*(int)j)&16383):(((x+8192+71*(int)j)&16383)-8192);
                if (u.a!=p || u.b!=(bp?-p:p) || u.c!=p) return 0;
            }
        }
    }
    return sizeof(CVWork);
}
"""


def engine(method):
    s=tr.parent(DENSE,True)
    a=s.index("#define CV_OCCUPIED 1")
    b=s.index(cg.DECL,a)
    s=s[a:b]
    if method!=OFFSET:
        s=tr.engine(s,method)
    return s


def unit(method,observer=""):
    if method==R2:
        require(not observer,"Original unit")
        return old.unit(R2)
    is_old=method==OFFSET
    require(observer in ("","trace","state"),"Observer")
    head="""#include <stdint.h>
static uint32_t *obs,cap,pos;
#define PUT(x) do { if (pos<cap) obs[pos]=(uint32_t)(x); ++pos; } while (0)
"""
    body=engine(method)
    size=32976 if is_old else tr.properties(method)["size"]
    math=cb.math_source().split(cb.BEFORE)[0]
    setup=old.ADAPTER
    extra=""
    if not is_old:
        math=tr.splice(math,tr.LABEL,tr.SOFT,"")
        setup=tr.splice(setup,"    for (uint32_t j=0;j<m;++j) {","    g_cav_ntemps=temps;","""    tr_body=(const uint8_t *)row;
    for (uint32_t i=0;i<3U*m;++i)
        if (!row[i] || row[i]< -(int)n || row[i]>(int)n) return 0xffffffffU;
""")
        extra=PACK
    init="    cv_error=0;\n"
    if observer=="state":
        head+=SNAP
        init+="    for (unsigned j=0;j<sizeof(work);++j) ((unsigned char *)&work)[j]=0;\n"
        if is_old:
            marker="                if (bp) cv_sweep"
            body=replace(body,marker,"                TR_SNAPSHOT(w,n,m,tape);\n"+marker)
    elif observer=="trace":
        head+=old.OBSERVE if is_old else TRACE
    setup=replace(setup,"    obs=buf;",init+"    obs=buf;")
    setup=replace(setup,"    return pos;","    return cv_error?0xffffffffU:pos;")
    return (head+math+body+f"\n_Static_assert(sizeof(CVWork)=={size}U,\"Work\");\n"
            "static CVWork work;\nstatic inline CVWork *cv_work(void) { return &work; }\n"+setup+old.AUDIT+extra)


class Leaf:
    def __init__(self,stack,method,observer=""):
        u=stack.enter_context(MathUnit(unit(method,observer)))
        self.fn=u.function("run",U32,PTR,PTR,PTR,*([U32]*7),PTR,PTR,U32)
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.size=32976 if method==OFFSET else 0
        if method!=R2:
            require(u.function("exhaustive",U32)()==0,"Nonlinear map")
        if method in tr.METHODS:
            self.size=u.function("roundtrip",U32)()
            require(self.size==tr.properties(method)["size"],"Packed roundtrip")


def snapshot(leaf,problem,tape,bethe,bp,temps=1):
    job=old.Job(problem,tape,bethe,bp,temps)
    cap=(leaf.size//4+1)*temps*(bethe+bp)
    job.buf=(U32*cap)()
    job.args=(*job.args[:-2],job.buf,cap)
    answer,raw,_=job.run(leaf)
    require(len(raw)==4*cap,"Expected forced full sweep")
    return answer,raw
