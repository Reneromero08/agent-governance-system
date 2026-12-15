"""Build the checked dense solver, optionally compiling repeated pairs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: share one witness policy across dense and compressed Lanczos products
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/multiplicity_build.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import functools
import json

import basis_guard as g
from basis_guard import z,require,HERE,digest,replace
from basis_build import WINNER,native,section,read,op,PTR,U32,MathUnit
import phase_search as products

DENSE="dense"
PLANS=(DENSE,g.FAST,g.SMALL)
P3="        uint32_t p2 = g_k2_cur_p[v2]++; g_k2_piv_u[p2] = v0; g_k2_piv_v[p2] = v1; g_k2_piv_w[p2] = bc;\n    }"


@functools.lru_cache(maxsize=2)
def checked_dense(host):
    plain=(native.source if host else z.b.source)(WINNER)
    expected=read("check_phase")["images"][WINNER] if host else z.PRIOR[WINNER]
    require(digest(plain.encode())==expected["source"],"Dense parent")
    protected=g.harden(z.source(g.SMALL,host))
    s=replace(plain,"len<off+6U*clauses","len!=off+6U*clauses")
    # Copy the checked raw scoring helpers and the final score gate from
    # the already tested build. Keep the dense projection code untouched.
    for fn,name in (("lan_try_yreg_3evec_cavity",z.NAMES[0]),("v6_try_yreg_ylan_cavity",z.NAMES[1])):
        start="static uint32_t "+fn+"("
        stop="static void run_op_"+name+"("
        s=replace(s,section(s,start,stop),section(protected,start,stop))
    marker="static int bk_matches("
    api=z.HOST if host else "void v11_leaf_complete(void);\n"
    s=replace(s,marker,api+marker)
    if host:
        s=replace(s,"    host_primary=t; host_diag=d;","    bk_committed=0;\n    host_primary=t; host_diag=d;")
    for code,name in zip(z.CODES,z.NAMES,strict=True):
        start="static void run_op_"+name+"("
        before=section(s,start,"\n}")
        fixed=section(protected,start,"\n}")
        tag="    uint32_t start_j = 0U, best_raw = "
        label="    HoloCapV10 out_cap = in_cap;" if code==40 else "    uint8_t sha_after[32];"
        stop="    /* m+1 distinguishes"
        body=replace(before,section(before,tag,"\n"),section(fixed,tag,"\n"))
        body=body[:body.index(label)]+fixed[fixed.index(stop):]
        s=replace(s,before,body)
    require("bk_project(" not in s and "v16_project(" in s and s.count("raw_fallback=")==4,"Dense gate")
    return s


# Minimum pivot degree, numerator and denominator of the maximum unique
# fraction. Only the choice of product changes. Both solve the same job.
ROUTES={"always":(2,1,1),"half":(8,1,2),"quarter":(12,1,4),"eighth":(16,1,8)}


def product(route):
    d,num,den=ROUTES[route]
    defs=f"#define MP_MIN {d}U\n#define MP_NUM {num}U\n#define MP_DEN {den}U\n"
    raw=(HERE/"phase_product.h").read_text()
    key="#if !V16_KEEP_PLAIN"
    s=replace(raw,key,defs+(HERE/"multiplicity_product.h").read_text()+"\n"+key)
    mark="        if (!pw) pw=1;"
    require(s.count(mark)==2,"Pivot dispatch")
    for args in ("x,0","0,row"):
        at=s.index(mark,s.index("static void "+("k2_matvec_int(" if args=="x,0" else "v16_exact(")))+len(mark)
        s=s[:at]+"""
        if (g_k2_cur_p[a]&MULT_FLAG) {
            mp_apply(n,@ARGS@,y,st,g_k2_cur_p[a]&~MULT_FLAG,pw);
            continue;
        }""".replace("@ARGS@",args)+s[at:]
    return s


@functools.lru_cache(maxsize=6)
def base(plan,host):
    require(plan in PLANS,"Unknown plan")
    return checked_dense(host) if plan==DENSE else g.harden(z.source(plan,host))


def source(plan,route=None,host=False):
    s=base(plan,host)
    if route:
        s=replace(s,(HERE/"phase_product.h").read_text(),product(route))
        require(s.count(P3)==6,"Unexpected pivot builders")
        s=s.replace(P3,P3+"\n    mp_prepare(n_vars);")
    return s


def vectors(route):
    s=products.source(WINNER)
    plain=(HERE/"phase_product.h").read_text()
    s=replace(s,plain,product(route))
    marker="#define V16_OFFSETS"
    s=replace(s,marker,"static int32_t g_k2_Y[K2_MAX_N][K2_MAX_N],g_k2_y[K2_MAX_NP];\n"+marker)
    return replace(s,"    return 1;\n}\nvoid product(","    mp_prepare(n);\n    return 1;\n}\nvoid product(")


def layout(plan,route):
    obj=z.assembly(source(plan,route))
    expected=dict(z.PRIOR[WINNER]["symbols"])
    if plan!=DENSE:
        expected["v16_store"]=z.size(plan)
    require(obj["symbols"]==expected,"Unexpected array")
    return obj


class Candidate:
    def __init__(self,stack,plan,route=None):
        self.unit=u=stack.enter_context(MathUnit(source(plan,route,True)))
        self.info=dict(source=u.source_sha256,assembly=u.assembly_sha256)
        self.entry=(u.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    u.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),u.function("poison",None,U32))
        self.done=u.function("basis_committed",U32)
        expected=9715680 if plan==DENSE else z.size(plan)
        require(u.function("basis_size",U32)()==expected,"Layout")

    def invoke(self,job):
        reply=job.invoke(self.entry)
        require(self.done()==int(job.code in z.CODES),"Completion")
        return reply


if __name__=="__main__":
    for plan in PLANS:
        print(plan,layout(plan,"half")["static_bytes"])
