"""Synthesize two exact small-domain OP56 cost tables after parity elimination.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: evaluate all residual assignment costs with a signed Walsh transform
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded W561 residual solver
CARRIER: catalytic_tape
GEOMETRY: original occupied words and disjoint phases sharing one clean index
TAPE-NATIVE LOOP: keep exact checked parity readbacks before constructing the transform
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/walsh_search.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import os
import re
import subprocess

import flip_build as base
from flip_build import replace,span,HERE,digest,require,op
from native_math import MathUnit,PTR

METHODS={"scalar":"blocks","packed":"wide_blocks"}
REJECT="return (P56Res){.rank=P56_MAX_XOR+1U};"
REG="void v11_register_plugin_wall4_gf2_probsat"
AUDIT=r"""
            arm_index=3;
            for (unsigned a=0;a<(1U<<n_free);++a) {
                uint32_t check[8]={0};
                for (unsigned i=0;i<n_free;++i) p56_set_bit(check,free_vars[i],(a>>i)&1U);
                p56_backsub(check,piv_col,rank);
                if (p56_eval_clauses(g_p56_res_cl,n_res_cl,check)!=(unsigned)w56.cost[a])
                    return (P56Res){.rank=P56_MAX_XOR+1U};
            }
"""


def generate(code,method,observe=False,defect=None):
    text=(HERE/"walsh.h").read_text()
    if defect=="coefficient":
        text=replace(text,"w56_add(0);","w56_add(0); w56_add(0);")
    elif defect=="switch":
        text=replace(text,"return state;","return state^1U;")
    else:
        require(defect is None,"Fault type")
    code=replace(code,"static F56Index f56;",f"#define W56_PACKED {int(method=='packed')}\n"+text)
    code=replace(code,"        int indexed=0;\n        if (cur_u && n_free) {",r"""        int indexed=0;
        int spectral=n_free<=12U;
        unsigned state=0;
        if (cur_u && spectral) {
            if (!w56_build(n_free,free_vars,rank,piv_col,n_res_cl)) """+REJECT+r"""
            state=w56_sync(n_free,free_vars,x,n_res_cl);
            if (state>=(1U<<n_free) || (unsigned)w56.cost[state]!=cur_u) """+REJECT+
            (AUDIT if observe else "")+r"""
        } else if (cur_u && n_free) {""")
    code=span(code,"            if ((fl&1023U)==0U) f56_reset","            uint32_t sup_mask",r"""            if ((fl&1023U)==0U) {
                if (spectral) {
                    state=w56_sync(n_free,free_vars,x,n_res_cl);
                    if (state>=(1U<<n_free) || (unsigned)w56.cost[state]!=cur_u) """+REJECT+r"""
                } else f56_reset(g_p56_res_cl,n_res_cl,x);
            }
            rng = p56_mix32(rng + fl);
            unsigned pick_c=spectral ? w56_pick(rng%cur_u,n_res_cl,x) : f56_pick(rng%cur_u);
            if (pick_c>=n_res_cl || f56_truth(g_p56_res_cl+pick_c,x)) """+REJECT+r"""
""")
    code=replace(code,"                if (indexed) tu=f56_move(v,cur_u,0);",r"""                if (spectral) tu=(unsigned)w56.cost[state^w56.form[v]];
                else if (indexed) tu=f56_move(v,cur_u,0);""")
    start="            f56_pivot_flip(x,chosen,piv_col,rank);"
    stop="            f56_event(1,fl" if observe else "            if (cur_u < res.best_unsat)"
    code=span(code,start,stop,r"""            if (spectral) {
                unsigned bit=w56.form[chosen];
                w56_toggle(x,bit,n_res_cl);
                state^=bit;
                cur_u=(unsigned)w56.cost[state];
            } else {
                f56_pivot_flip(x,chosen,piv_col,rank);
                if (indexed) cur_u=f56_move(chosen,cur_u,1);
                else {
                    cur_u=p56_eval_clauses(g_p56_res_cl,n_res_cl,x);
                    f56_reset(g_p56_res_cl,n_res_cl,x);
                }
            }
""")
    # The minimum is stable in ascending assignment order. In the timed
    # build, materialize only the winning mask. Observers expand all
    # visited masks to check the exact same trace as the scalar original.
    if observe:
        code=replace(code,"                uint32_t tu = p56_eval_clauses(g_p56_res_cl, n_res_cl, tx);",
                    "                uint32_t tu=(unsigned)w56.cost[mask];")
    else:
        code=span(code,"            uint32_t lim = 1U << n_free;","        }\n    }\n\n    return res;",r"""            unsigned size=1U<<n_free, winner=size;
            for (unsigned a=0;a<size;++a) {
                unsigned u=(unsigned)w56.cost[a];
                if (u<res.best_unsat) {
                    res.best_unsat=u;
                    winner=a;
                    if (!u) break;
                }
            }
            if (winner<size) {
                for (unsigned w=0;w<8;++w) res.sol_x[w]=0;
                for (unsigned i=0;i<n_free;++i) p56_set_bit(res.sol_x,free_vars[i],(winner>>i)&1U);
                p56_backsub(res.sol_x,piv_col,rank);
            }
""")
    return replace(code,"    }\n\n    return res;\n}\n\nstatic void p56_emit_reject",
                   "        if (p56_eval_clauses(g_p56_res_cl,n_res_cl,res.sol_x)!=res.best_unsat) "+REJECT+
                   "\n    }\n\n    return res;\n}\n\nstatic void p56_emit_reject")


def plugin(method,defect=None):
    return generate(base.plugin(METHODS[method]),method,False,defect)


def compile_host(stack,method,observe=False,defect=None):
    text=generate(base.source(METHODS[method],observe),method,observe,defect)
    unit=stack.enter_context(MathUnit(text))
    reader=unit.function("metrics",None,PTR) if observe else None
    return op.function(unit),reader,dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


def preflight(method):
    body=plugin(method)
    base.build.compile_unit(body)
    opts=[x for x in base.build.flags() if x!="-Werror"]
    result=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-x","c","-S","-o","-","-"],input=body,
                          text=True,check=True,capture_output=True,cwd=HERE,env={**os.environ,"LC_ALL":"C"})
    require(REG.split()[1]+":" in result.stdout and not
            re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",result.stdout),"Freestanding code")
    data={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",result.stdout)}
    require("w56_store" in data and "f56" not in data,"Workspace")
    frames={}
    for chunk in result.stderr.split("In function ")[1:]:
        f=re.search(r"(run_op_wall4_gf2_probsat|[pfw]56_\w+)",chunk.splitlines()[0])
        n=re.search(r"stack usage (?:is|might be) (\d+) bytes",chunk)
        if f and n:
            frames[f[1]]=int(n[1])
    require("run_op_wall4_gf2_probsat" in frames,"Frames")
    return dict(source=digest(body.encode()),assembly=digest(result.stdout.encode()),static_bytes=sum(data.values()),
                bss=data,frames=frames)
