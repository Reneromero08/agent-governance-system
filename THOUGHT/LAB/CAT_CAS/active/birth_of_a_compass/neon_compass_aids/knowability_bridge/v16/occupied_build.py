"""Specialize an R601 chain for two availability maps and an independently sealed physical route.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: vary the borrowable words without changing the numerical answer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two caller-supplied read-only masks and fixed selector
CARRIER: catalytic_tape
GEOMETRY: 4000 addressable words, each map must admit at least two
TAPE-NATIVE LOOP: authorize both words before reading, execute the pinned reversible stage and seal both traces
REPRO: repository Python -B -W error v16/occupied_search.py
HARDWARE DEPENDENCY: GCC for guest preflight, Linux x86-64 for timing
"""

import ctypes as c
import json
import os
import re
import subprocess

import native_chain as chain
from native_math import HERE,U32,PTR,MathUnit,digest
from reversible import require
from seal_build import pin,replace,flags,compile_unit

METHODS=("scan","prefix","sample","table")


def specialize(body,method,observer=False,fault=None):
    if observer:
        body=chain.observed(body)
    index=METHODS.index(method)
    body=replace(body,"    uint8_t hash[32];","    uint8_t hash[32],physical[32];")
    body=replace(body,"static int r60_run(",'#include "occupied.h"\nstatic int r60_run(')
    body=replace(body,"    if (size<24U",r"""    if (size<1028U || r60_load(p)!=0x31323652U) return 0;
    const uint8_t *masks=p+4;
    R62Index order[2];
    if (!r62_build(order,masks) || !r62_build(order+1,masks+500)) return 0;
    p+=1004U;
    size-=1004U;
    if (size<24U""")
    body=replace(body,"    V16Seal trace;","    V16Seal trace,route;\n    seal_init(&route);")
    path=r"""        uint32_t arm=s&1U;
        const uint8_t *mask=masks+500U*arm;
        R60Route r=r62_route(order+arm,mask,s);
"""
    if fault:
        change={"forbidden":"r.i=1U;","alias":"r.j=r.i;","outside":"r.j=4000U;",
                "swap":"uint32_t t=r.i; r.i=r.j; r.j=t;"}[fault]
        path+="        if (k+1U==count) { "+change+" }\n"
    path+=r"""        if (!r62_allowed(mask,r.i) || !r62_allowed(mask,r.j) || r.i==r.j) return 0;"""
    body=replace(body,"        R60Route r=r60_route(s);",path)
    body=replace(body,"        r60_absorb(&trace,s);",
                 "        r60_absorb(&route,r.i|(r.j<<16));\n        r60_absorb(&trace,s);")
    body=replace(body,"    seal_close(&trace);","    seal_close(&trace);\n    seal_close(&route);\n"
                 "    for (uint32_t i=0;i<32;++i) out->physical[i]=route.block[i];")
    return f"#define R62_PICK {index}\n"+body


def source(method,observer=False,fault=None):
    body=specialize(chain.core(),method,observer,fault)
    return body+r"""
_Static_assert(sizeof(R60End)==80,"Result ABI");
int run_host(volatile uint32_t *t,const uint8_t *pkt,uint32_t size,R60End *out) {
    return r60_run(t,pkt,size,out);
}
uint32_t policy_bytes(void) { return 2U*sizeof(R62Index); }
int enumerate_ranks(const uint8_t *mask,uint32_t *out) {
    R62Index d;
    if (!r62_build(&d,mask)) return 0;
    for (uint32_t i=0;i<d.count;++i) out[i]=r62_select(&d,mask,i);
    return r62_select(&d,mask,d.count)==4000U ? (int)d.count:-1;
}
"""


def guest(method):
    # Expand only the chain in the isolated guest translation unit. Other
    # registry providers and the standard R601 path remain separate.
    chain.core()
    text=(HERE/"reversible_guest.c").read_text()
    head=(HERE/"reversible_chain.h").read_text()
    text=replace(text,'#include "reversible_chain.h"',specialize(head,method))
    text=replace(text,"sizeof(R60End)==48U","sizeof(R60End)==80U")
    text=replace(text,r'\"opcode\":60,\"op_name\":\"R601\"',r'\"opcode\":62,\"op_name\":\"R621\"')
    text=replace(text,'60U,"R601",','62U,"R621",')
    text=replace(text,"r601_refused","r621_refused")
    text=replace(text,"v11_serial_put_sha(end.hash);",r"""v11_serial_put_sha(end.hash);
    v11_serial_puts("\",\"route_sha256\":\""); v11_serial_put_sha(end.physical);""")
    return text


def preflight(method):
    body=guest(method)
    compile_unit(body)
    options=[x for x in flags() if x!="-Werror"]
    run=subprocess.run(["gcc","-pipe",*options,"-Wstack-usage=1","-x","c","-S","-o","-","-"],
                       input=body,capture_output=True,text=True,cwd=HERE,check=True,env={**os.environ,"LC_ALL":"C"})
    require("r60_leaf:" in run.stdout and not re.search(r"\b(?:call|jmp)\s+__\w+",run.stdout),"Build")
    estimates={}
    for row in run.stderr.split("In function ")[1:]:
        label=re.search(r"(r6[02]_\w+)",row.splitlines()[0])
        frame=re.search(r"stack usage (?:is|might be) (\d+) bytes",row)
        if label and frame:
            estimates[label[1]]=int(frame[1])
    require("r60_leaf" in estimates,"Missing guest frame")
    return dict(method=method,source=digest(body.encode()),assembly=digest(run.stdout.encode()),frames=estimates)


def compile_host(group,method,observer=False,fault=None):
    u=group.enter_context(MathUnit(source(method,observer,fault)))
    run=chain.function(u)
    check=u.function("enumerate_ranks",c.c_int,c.c_char_p,PTR)
    size=u.function("policy_bytes",U32)()
    return run,check,dict(source=u.source_sha256,assembly=u.assembly_sha256,index_bytes=size)
