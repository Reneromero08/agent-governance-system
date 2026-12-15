"""Lower the fixed-model OP57 kernel to explicit little-endian input reads.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: eliminate duplicate clean feature and model storage in the queue
BRANCH_STATUS: OPEN
OFF_MOONSHOT: external immutable model input, counted separately
CARRIER: catalytic_tape
GEOMETRY: one validated 4908-byte header with 1084 bytes per member
TAPE-NATIVE LOOP: retain dirty arithmetic and closure checks while removing redundant clean copies
REPRO: repository Python -B -W error v16/check_direct.py
HARDWARE DEPENDENCY: GCC for 32-bit measurements
"""

import re
import subprocess

import fixed_build
from native_math import HERE,digest
from reversible import require
import seal_build
from seal_build import replace

# offset, count, row stride in elements, encoding
FIELDS={
    "Wlow":(0,1024,32,"i16"),"Wfull":(2048,1024,32,"i16"),
    "SVh":(4096,192,32,"i16"),"U":(4480,192,6,"i16"),
    "x":(12,128,32,"i16"),"yteach":(268,32,0,"i16"),
    "pv":(332,128,32,"i16"),"pu":(588,128,32,"i16"),"ps":(844,4,0,"i32"),
    "plv_clean":(860,8,0,"u16"),"plv_corrupt":(876,8,0,"u16"),
    "mtp_draft":(892,4,0,"u32"),"mtp_verif":(908,4,0,"u32"),
    "pr_A":(924,64,8,"u16"),"pr_b":(1052,8,0,"u16"),"pr_fb":(1068,8,0,"u16")
}


def span(code,start,end,replacement):
    a=code.index(start)
    b=code.index(end,a)
    return code[:a]+replacement+code[b:]


def checked_layout():
    for fields,pos,end in ((list(FIELDS.values())[:4],0,4864),(list(FIELDS.values())[4:],12,1084)):
        for offset,count,stride,encoding in fields:
            require(pos==offset and (not stride or count%stride==0),"Bad layout")
            pos+=count*int(encoding[1:])//8
        require(pos==end,"Incomplete row")


def source(fault=None,*,native=False):
    checked_layout()
    code=fixed_build.source("both",fault,native)
    code=span(code,"/* Static BSS buffers","static void p57_emit_reject",r"""
/* The registry is single-threaded and this direct leaf cannot be routed.
 * Both read-only views are cleared after each call, including on refusal.
 * All integer reads are bytewise, even when the input is unaligned. */
static const uint8_t *f61_model, *f61_row;
""")
    code=span(code,"    /* Exact V15.1 Blind Payload Layout","    uint32_t patch_k",r"""
    if (!pay || pay_len!=F61_JOB || pay!=f61_row || !f61_model) { f61.failed=1; return; }
""")
    for off in (4,8,12):
        code=replace(code,f"p57_u32(pay + {off}U)",f"p57_u32(pay + {off-4}U)")
    code=span(code,"    uint32_t o = 16U;","    /* Verify external SHA",
              "    const uint8_t *ext_commit=f61_model+4864U;\n")
    require(code.count("pay + wlow_off")==2,"SHA source count")
    code=code.replace("pay + wlow_off","f61_model")
    code=span(code,"    uint8_t data[5984];","    seal_init(&seal);","")
    code=span(code,"        f61_copy(data+4,job,12);","        f61.commits=",
              "        f61_model=p+12;\n        f61_row=job;\n")
    code=replace(code,"run_op_factored_neural_patch(t,d,data,5984,before,packet,holo,packet_size,abc);",
                 "run_op_factored_neural_patch(t,d,job,F61_JOB,before,packet,holo,packet_size,abc);\n"
                 "        f61_row=f61_model=0;")
    code=replace(code,"p57_compute_dpr_from_W(const int16_t W[P57_D][P57_D])",
                 "p57_compute_dpr_from_W(const uint8_t *W)")
    for index in ("i","j"):
        code=replace(code,"(int64_t)W[k]["+index+"]","(int64_t)p57_i16(W+2U*(32U*k+"+index+"))")
    code=replace(code,"p57_plv_disp(const uint16_t angs[8])","p57_plv_disp(const uint8_t *angs)")
    code=replace(code,"angs[h]","(uint16_t)p57_i16(angs+2U*h)")
    for i,(name,(start,_,stride,encoding)) in enumerate(FIELDS.items()):
        label="g_p57_"+name
        ptr=f"({'f61_model' if i<4 else 'f61_row'}+{start}U)"
        if name in ("Wlow","Wfull","plv_clean","plv_corrupt"):
            code=replace(code,"("+label+")","("+ptr+")")
        if label not in code:
            require(name in ("Wfull","plv_clean","plv_corrupt"),"Missing field "+name)
            continue
        op={"i16":"p57_i16","u16":"(uint16_t)p57_i16","u32":"p57_u32","i32":"(int32_t)p57_u32"}[encoding]
        scale=int(encoding[1:])//8

        def load(match):
            pos=match[1] if not stride else f"({stride}U*({match[1]})+({match[2]}))"
            return f"({op}({ptr}+{scale}U*({pos})))"

        code,n=re.subn(label+r"\[([^]\n]+)\]"*(2 if stride else 1),load,code)
        require(n>=1 and label not in code,"Unresolved input "+label)
    require("g_p57_" not in code and "data[5984]" not in code,"Unexpected allocation")
    return code


def preflight():
    body=source()
    seal_build.compile_unit(body)
    flags=[x for x in seal_build.flags() if x!="-Werror"]
    import os
    proc=subprocess.run(["gcc","-pipe",*flags,"-Wstack-usage=1","-S","-x","c","-o","-","-"],
                        input=body,text=True,cwd=HERE,capture_output=True,check=True,env={**os.environ,"LC_ALL":"C"})
    asm=proc.stdout
    require(not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"32-bit build requirements")
    labels={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",asm)
            if k.startswith(("f61","seal","g_p57_"))}
    frames={}
    for line in proc.stderr.split("In function ")[1:]:
        frame=re.search(r"stack usage (?:is|might be) (\d+) bytes",line)
        name=re.search(r"(f61_\w+|run_op_factored_neural_patch|p57_\w+|seal_\w+|sha256_\w+)",line.splitlines()[0])
        if name and frame:
            frames[name[1]]=int(frame[1])
    require(labels==dict(f61=196,seal=104,f61_row=4,f61_model=4) and
            {"f61_leaf","run_op_factored_neural_patch"}<=frames.keys() and
            "f61_queue:" not in asm,"Review compiler layout")
    return dict(source=digest(body.encode()),assembly=digest(asm.encode()),frames=frames,
                objects=labels,object_bytes=sum(labels.values()))
