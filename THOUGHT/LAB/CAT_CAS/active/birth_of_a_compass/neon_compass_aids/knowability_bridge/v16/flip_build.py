"""Generate bounded incremental ProbSAT variants from the exact OP56 revision 2 source.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: accelerate both OP56 search arms while preserving every transition and proof
BRANCH_STATUS: OPEN
OFF_MOONSHOT: readout of the V15.1 raw CNF workload
CARRIER: catalytic_tape
GEOMETRY: at most 1980 consecutive words, one active before-image at a time
TAPE-NATIVE LOOP: inject, extract, invert and verify each parity word before elimination
REPRO: repository Python -B -W error v16/flip_search.py
HARDWARE DEPENDENCY: GCC for 32-bit build checks
"""

import json
import os
import re
import subprocess

import native_op57 as op
from native_math import HERE,digest
from reversible import require
import seal_build as build
from seal_build import D,pin,replace

NAME="plugin_wall4_gf2_probsat.c"
R2="eed97e635ce0eb62ef4b6bcd6272bfb5f7739a6dbdd215249a8ecee234c72baf"
METHODS={"blocks":(4608,0),"tree":(4608,1),"wide":(16384,1),"wide_blocks":(16384,0)}


def reference():
    prior=json.loads(pin(op.AUDIT/"hardening_receipt.json",
                         "76bcb86a5619430535465f79c32deffe962aff52795e6aa1a37fbf80b72c5c84"))
    require(build.CONTROL["full_source_sha256"][NAME]==prior["full_source_sha256"][NAME]==R2,"OP56 revision")
    return pin(D/NAME,R2)


def span(s,start,end,new):
    a=s.index(start)
    b=s.index(end,a)
    return s[:a]+new+s[b:]


def layout(s,capacity,tree,fault):
    s=span(s,"typedef struct {\n    uint8_t v[3];","/* Static BSS",r"""typedef struct {
    uint8_t v[3], fmask;
} P56Clause;

static inline uint32_t f56_key(P56Clause c) {
    return c.v[0] | ((uint32_t)c.v[1]<<8) | ((uint32_t)c.v[2]<<16);
}

""")
    s=replace(s,"static uint32_t  g_p56_order","static uint16_t  g_p56_order")
    header=(HERE/"flip_index.h").read_text()
    if fault in ("inject","inverse","read"):
        if fault=="read":
            header=replace(header,"uint32_t result=*p^before;","uint32_t result=(*p^before)^1U;")
        else:
            i=header.index("    *p^=input;") if fault=="inject" else header.rindex("    *p^=input;")
            header=header[:i]+header[i+len("    *p^=input;"):]
    else:
        require(fault is None,"Unknown omission")
    defs=f"#define F56_EDGES {capacity}U\n#define F56_TREE {tree}\n"
    s=span(s,"static uint32_t  g_p56_base_t","static uint32_t p56_eval_clauses",defs+header+"\n")
    s=span(s,"        uint32_t sat = 0U;","    }\n    return u;",
           "        u+=f56_truth(cl+c,x)==0;\n")
    s=span(s,"        g_p56_cl[c].neg[0]","        /* Clause is falsified","")
    for term in ("idx","g_p56_order[j - gap]","g_p56_order[i]","g_p56_order[j]"):
        s=replace(s,f"g_p56_cl[{term}].key",f"f56_key(g_p56_cl[{term}])")
    return s


def pure(s):
    s=replace(s,"    res.best_unsat = cur_u;\n    for (uint32_t w = 0U;",
              """    if (cur_u) {
        if (!f56_graph(g_p56_cl,n_cl,0)) return (P56Res){.rank=P56_MAX_XOR+1U};
        f56_reset(g_p56_cl,n_cl,x);
    }
    res.best_unsat = cur_u;
    for (uint32_t w = 0U;""")
    s=span(s,"        uint32_t nu = 0U;","        uint32_t best_v = g_p56_cl",r"""        rng = p56_mix32(rng + fl);
        uint32_t pick_c=f56_pick(rng%cur_u);
        if (pick_c>=n_cl || f56.truth[pick_c]) return (P56Res){.rank=P56_MAX_XOR+1U};
""")
    s=span(s,"            p56_set_bit(x, v, p56_get_bit(x, v) ^ 1U);","            if (tu < best_tu)",
           "            uint32_t tu=f56_move(v,cur_u,0);\n")
    return replace(s,"        cur_u = p56_eval_clauses(g_p56_cl, n_cl, x);",
                   "        cur_u=f56_move(chosen,cur_u,1);")


def hybrid(s):
    s=span(s,"    /* Catalytically XOR-borrow","    uint8_t piv_col[P56_MAX_XOR];",r"""    for (uint32_t r=0;r<n_xor;++r) {
        unsigned idx=r*9U;
        for (unsigned w=0;w<P56_WORDS;++w) {
            g_p56_origin[r][w]=(r>>5)==w ? 1U<<(r&31U) : 0U;
            if (!f56_borrow(tape+idx+w,g_p56_xor_raw[r][w],&g_p56_mat[r][w]))
                return (P56Res){.rank=P56_MAX_XOR+1U};
        }
        uint32_t rhs;
        if (!f56_borrow(tape+idx+8U,g_p56_xor_rhs[r],&rhs))
            return (P56Res){.rank=P56_MAX_XOR+1U};
        g_p56_rhs[r]=(uint8_t)rhs;
    }

""")
    s=span(s,"    /* EXACT CATALYTIC XOR UNCOMPUTE */","    return res;","")
    start="        for (uint32_t fl = 1U; fl <= max_flips && cur_u > 0U && n_free > 0U; fl++) {"
    s=replace(s,start,r"""        int indexed=0;
        if (cur_u && n_free) {
            indexed=f56_graph(g_p56_res_cl,n_res_cl,piv_row_of);
            f56_reset(g_p56_res_cl,n_res_cl,x);
        }
"""+start)
    s=span(s,"            /* Focused GF(2)-support ProbSAT","            uint32_t sup_mask",r"""            if ((fl&1023U)==0U) f56_reset(g_p56_res_cl,n_res_cl,x);
            rng = p56_mix32(rng + fl);
            uint32_t pick_c=f56_pick(rng%cur_u);
            if (pick_c>=n_res_cl || f56.truth[pick_c]) return (P56Res){.rank=P56_MAX_XOR+1U};

""")
    a=s.index("                uint32_t tx[P56_WORDS];")
    b=s.index("                if (tu < best_tu)",a)
    fallback=s[a:b].replace("uint32_t tu =","tu =")
    s=s[:a]+"""                uint32_t tu;
                if (indexed) tu=f56_move(v,cur_u,0);
                else {
"""+fallback+"""                }
"""+s[b:]
    s=replace(s,"""            p56_set_bit(x, chosen, p56_get_bit(x, chosen) ^ 1U);
            p56_backsub(x, piv_col, rank);
            cur_u = p56_eval_clauses(g_p56_res_cl, n_res_cl, x);""",r"""            f56_pivot_flip(x,chosen,piv_col,rank);
            if (indexed) cur_u=f56_move(chosen,cur_u,1);
            else {
                cur_u=p56_eval_clauses(g_p56_res_cl,n_res_cl,x);
                f56_reset(g_p56_res_cl,n_res_cl,x);
            }""")
    for arm in ("pure","hyb"):
        start=s.index("    P56Res "+arm+" ")
        i=s.index("\n",start)
        s=s[:i]+f"""
    if ({arm}.rank>P56_MAX_XOR) {{
        p56_emit_reject("transition_check_failed",sha_before,initrd_sha,holo_sha,initrd_len,abc_sha);
        return;
    }}"""+s[i:]
    return s


def plugin(method,fault=None):
    s=reference()
    if method=="r2":
        require(fault is None,"Historical control")
        return s
    s=hybrid(pure(layout(s,*METHODS[method],fault)))
    require(all(k not in s for k in ("g_p56_unsat_idx","g_p56_base_t",".neg[",".key")),"Stale storage")
    return s


def instrument(code,method):
    """Record the actual walk in a sibling build. No trace calls enter the clocks."""
    code=replace(code,"static P56Res p56_run_pure_probsat",r"""
#include "seal_stream.h"
static V16Seal walk;
static uint32_t decisions,arm_index;
static void f56_feed(uint32_t v) {
    for (unsigned j=0;j<4;++j) seal_add(&walk,(uint8_t)(v>>(8*j)));
}
static void f56_event(uint32_t arm,uint32_t fl,uint32_t rng,uint32_t clause,uint32_t chosen,
                      uint32_t cur,const uint32_t *x) {
    ++decisions;
    f56_feed(arm); f56_feed(fl); f56_feed(rng); f56_feed(clause); f56_feed(chosen); f56_feed(cur);
    for (unsigned k=0;k<8;++k) f56_feed(x[k]);
}
void metrics(uint32_t *dest) {
    seal_close(&walk);
    for (unsigned i=0;i<8;++i) dest[i]=p56_u32(walk.block+4*i);
    dest[8]=decisions;
    dest[9]=arm_index;
}

static P56Res p56_run_pure_probsat""")
    require(code.count("if (tu < best_tu)")==2,"Missing scored moves")
    code=code.replace("if (tu < best_tu)","f56_feed(v); f56_feed(tu); if (tu < best_tu)")
    require(code.count("if (cur_u < res.best_unsat)")==2,"Missing committed moves")
    for arm in (1,0):
        spot=code.rindex("if (cur_u < res.best_unsat)") if arm else code.index("if (cur_u < res.best_unsat)")
        code=code[:spot]+f"f56_event({arm},fl,rng,pick_c,chosen,cur_u,x);\n"+code[spot:]
    code=replace(code,"                if (tu < res.best_unsat) {",
                 "                f56_event(2,mask,0,0,0,tu,tx);\n                if (tu < res.best_unsat) {")
    if method!="r2":
        marker="            indexed=f56_graph(g_p56_res_cl,n_res_cl,piv_row_of);"
        code=replace(code,marker,marker+"\n            arm_index=indexed?1U:2U;")
    return code


def source(method,observe=False,fault=None):
    text=plugin(method,fault).split("void v11_register_plugin_wall4_gf2_probsat",1)[0]
    text=replace(text,'#include "holo_v11_abi.h"',"")
    if observe:
        text=instrument(text,method)
    entry=op.source(op.guarded()).split("int host_op57(",1)[1]
    entry=replace(entry,"run_op_factored_neural_patch","run_op_wall4_gf2_probsat")
    if observe:
        marker="    pos=completed=overrun=routed=0;"
        entry=replace(entry,marker,marker+"\n    seal_init(&walk); decisions=arm_index=0;")
    return op.math_services()+text+"\nint host_op57("+entry


def preflight(method):
    body=plugin(method)
    build.compile_unit(body)
    opts=[x for x in build.flags() if x!="-Werror"]
    pre=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-x","c","-S","-o","-","-"],
                       input=body,text=True,check=True,capture_output=True,cwd=HERE,env={**os.environ,"LC_ALL":"C"})
    require("v11_register_plugin_wall4_gf2_probsat:" in pre.stdout and not
            re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",pre.stdout),"Freestanding build")
    labels={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",pre.stdout)}
    frames={}
    for chunk in pre.stderr.split("In function ")[1:]:
        name=re.search(r"(run_op_wall4_gf2_probsat|[pf]56_\w+)",chunk.splitlines()[0])
        frame=re.search(r"stack usage (?:is|might be) (\d+) bytes",chunk)
        if name and frame:
            frames[name[1]]=int(frame[1])
    require(labels and "run_op_wall4_gf2_probsat" in frames,"Resource accounting")
    return dict(source=digest(body.encode()),assembly=digest(pre.stdout.encode()),bss=labels,
                static_bytes=sum(labels.values()),frames=frames)
