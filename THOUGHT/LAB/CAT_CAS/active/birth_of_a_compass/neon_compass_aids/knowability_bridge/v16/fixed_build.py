"""Generate fixed-model queues from the exact OP57 callback, without editing the baseline.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reuse only invariant model arithmetic and independently confirmed tape digests
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: one 4864-byte model, 1084 bytes per job and two occupied arrays
TAPE-NATIVE LOOP: execute the pinned arithmetic, validate each boundary, stop before any successor on refusal
REPRO: python3 -B v16/fixed_build.py
HARDWARE DEPENDENCY: GCC, native Linux for timing
"""

import hashlib
import json
from pathlib import Path
import subprocess

import native_op57 as op
import seal_build as build
from seal_build import HERE,pin,replace
from reversible import require

METHODS={"r2":(False,False,False),"control":(False,False,False),
         "decimal":(True,False,False),"model":(True,True,False),
         "tape":(True,False,True),"both":(True,True,True)}


def specialize(method,fault=None):
    decimal,model,tape = METHODS[method]
    code=op.plugin(op.historical() if method=="r2" else op.guarded())
    # Reuse the exact numerical and serialization path, changing the receiver.
    for old,new in (("v11_serial_putc","v16_putc"),("v11_serial_puts","v16_puts"),
                    ("v11_serial_put_u32","v16_decimal"),("v11_serial_put_sha","v16_sha"),
                    ("v11_emit_json_begin","v16_begin"),("v11_emit_json_end","v16_end")):
        code=code.replace(old,new)
    code=replace(code,"v11_leaf_complete();","++f61.commits;")
    marker="    int restored = v11_sha_eq(sha_before, sha_after);"
    record=("0,p_sol,selected_sha" if method=="r2" else "guard.fallback,p_sol,guard.sequence")
    code=replace(code,marker,marker+"\n    if (!restored || !nk_det || !base_locked_ok || !mtp_exact) f61.failed=1;"
                 +"\n    f61_result("+record+");")
    if decimal:
        a=code.index("static void p57_u64_json")
        b=code.index("/* Inputs are int32",a)
        code=(code[:a]+code[b:]).replace("p57_u64_json(","f61_decimal(")
    if model:
        begin="    for (unsigned k=0; k<P57_D; ++k) for (unsigned i=0; i<P57_D; ++i) {"
        end="    P57Trace chained, independent;"
        a=code.index(begin,code.index("    uint32_t max_weight_error=0;"))
        b=code.index(end,a)
        snippet=code[a:b]
        code=replace(code,snippet,"""    if (!f61.ready) {
"""+snippet+"""        f61.sse=weight_sse;
        f61.energy=weight_energy;
        f61.maximum=max_weight_error;
    } else {
        weight_sse=f61.sse;
        weight_energy=f61.energy;
        max_weight_error=f61.maximum;
    }
""")
        code=replace(code,"""    uint32_t dpr_low_q8  = p57_compute_dpr_from_W(g_p57_Wlow);
    uint32_t dpr_full_q8 = p57_compute_dpr_from_W(g_p57_Wfull);""","""    if (!f61.ready) {
        f61.dpr_low=p57_compute_dpr_from_W(g_p57_Wlow);
        f61.dpr_full=p57_compute_dpr_from_W(g_p57_Wfull);
    }
    uint32_t dpr_low_q8=f61.dpr_low,dpr_full_q8=f61.dpr_full;""")
    if tape:
        for toggle,dst in enumerate(("kb","ka")):
            code=replace(code,"v11_sha256_bytes((const uint8_t *)HOLO_V11_KILL_ADDR, HOLO_V11_WORK_BYTES, "+dst+");",
                         f"f61_diagnostic(kill_tape,{toggle},{dst});")
        needle="v11_sha256_bytes((const uint8_t *)HOLO_V11_TAPE_ADDR, check_bytes, sha_after);"
        require(code.count(needle)==2,"Expected one success and one failure")
        i=code.rindex(needle)
        code=code[:i]+"f61_after(tape,kill_tape,check_bytes,sha_after);"+code[i+len(needle):]
    if fault=="diagnostic":
        code=replace(code,"    f61_diagnostic(kill_tape,1,ka);",
                     "    if (f61.ready) kill_tape[133]^=1;\n    f61_diagnostic(kill_tape,1,ka);\n"
                     "    if (f61.ready) kill_tape[133]^=1;")
    elif fault=="feedback":
        code=replace(code,"    p57_emit_guard(&guard);",
                     "    if (f61.ready) guard.factored[2][1]^=1;\n    p57_emit_guard(&guard);")
    elif fault in ("dirty","duplicate","missing"):
        mutation={"dirty":"tape[4094]^=1;","duplicate":"++f61.commits;","missing":"--f61.commits;"}[fault]
        code=replace(code,"    ++f61.commits;","    ++f61.commits;\n    if (f61.ready) { "+mutation+" }")
    else:
        require(fault is None,"Unknown test")
    return f"#define F61_REUSE_TAPE {int(tape)}\n#define F61_DECIMAL {int(decimal)}\n"+(
        (HERE/"fixed_model.h").read_text()+"\n"+code+"\n"+(HERE/"fixed_queue.c").read_text())


def source(method,fault=None,native=False):
    controls=json.loads((HERE/"sink_receipt.json").read_bytes())["sources"]
    for name in ("seal_guest.c","seal_calls.h","seal_stream.h"):
        pin(HERE/name,controls[name])
    if not native:
        return '#include "seal_guest.c"\n'+specialize(method,fault)
    bridge=op.math_services()+r"""
#define F61_HOST 1
static void v16_write(const char *s,uint32_t n) {
    while (n--) write_byte((uint8_t)*s++);
}
"""
    stream=(HERE/"seal_guest.c").read_text()
    stream=stream[stream.index('#include "seal_stream.h"'):]
    return bridge+stream+"\n"+specialize(method,fault)+r"""
uint32_t state_bytes(void) { return sizeof(F61State); }
int host_queue(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,uint32_t n,
               const uint8_t *bindings,uint8_t *out,uint32_t limit,uint32_t *commits) {
    if (n<64) return -1;
    primary=t; diagnostic=d; sink=out; cap=limit;
    pos=completed=overrun=routed=0;
    f61_leaf(t,d,p+64,n-64,bindings,bindings+32,p+24,n,bindings+64);
    *commits=completed;
    return overrun ? -1:(int)pos;
}
"""


def syntax(method,fault=None):
    code=source(method,fault)
    build.compile_unit(code)
    return hashlib.sha256(code.encode()).hexdigest()


if __name__=="__main__":
    for label in METHODS:
        print(label,syntax(label))
