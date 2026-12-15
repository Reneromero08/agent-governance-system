"""Build a phase-shared workspace for nine serial legacy callbacks.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: lower peak static storage while preserving integer Lanczos and all registered calls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite workspace lifetime optimization
CARRIER: catalytic_tape
GEOMETRY: original 4096-word tapes and one phase-shared 36-row workspace
TAPE-NATIVE LOOP: compute on occupied words, restore and compare every word and the reply
REPRO: repository Python -B -W error v16/check_phase.py
HARDWARE DEPENDENCY: GCC 32-bit compilation
"""

import json
import os
import re
import subprocess

import ritz_build as ritz
from ritz_build import HERE,WRAPPER,LEGACY,CONTROL,pin,replace
from native_math import digest
from reversible import require

METHODS={"direct":(0,0),"offsets":(1,0),"dense_plain":(0,1),"mixed":(1,1)}
K2=(11,14,22,24,29,40)
OPS=(10,12,35,*K2)

TABLE_CHECK=r"""        if (count>160U || pos+4U+((count+3U)&~3U)+tail>len) return 0;
        /* The tables have a single starting state and 715 terminal
         * coefficients. Validate the actual transition ranges before
         * any consumer can switch the live member of the workspace. */
        uint32_t base=header-40U;
        for (uint32_t i=0;i<base;i+=4U) if (rd_u32(pay+i)>15U) return 0;
        uint32_t cur=rd_u32(pay+base);
        if (cur!=1U) return 0;
        for (uint32_t k=0;k<4U;++k) {
            uint32_t next=rd_u32(pay+base+4U*(k+1U));
            uint32_t off=rd_u32(pay+base+20U+4U*k);
            if (!next || next>715U || off>n || 10U*cur>n-off) return 0;
            for (uint32_t i=0;i<10U*cur;++i)
                if (rd_u16(pay+header+2U*(off+i))>=next) return 0;
            cur=next;
        }
        if (cur!=715U) return 0;
        for (uint32_t i=0;i<16U;++i) {
            uint32_t a=pay[pos-32U+i],s=pay[pos-16U+i];
            if (s && (a>count || s>count-a)) return 0;
        }
        for (uint32_t i=0;i<count;++i) if (pay[pos+4U+i]>=10U) return 0;
        return 1;"""


def declaration(s,name):
    candidates=[l for l in s.splitlines() if l.startswith("static ") and " "+name+"[" in l]
    require(len(candidates)==1,"Ambiguous array "+name)
    return candidates[0]


def section(s,start,stop):
    a=s.index(start)
    return s[a:s.index(stop,a)]


def project():
    h=(HERE/"ritz.h").read_text()
    require(h.count("int16_t q[][K2_MAX_NP], ")==2,"Project signature")
    h=h.replace("int16_t q[][K2_MAX_NP], ","")
    h,n=re.subn(r"\bq\[([^\]]+)\]",r"v16_row(\1)",h)
    require(n==6 and "q[" not in h,"Row readers")
    return h


def legacy(method):
    if method=="r2":
        return ritz.original()
    if method=="ritz":
        return ritz.transformed().replace('#include "ritz.h"',(HERE/"ritz.h").read_text())
    offsets,dense=METHODS[method]
    src=ritz.transformed()
    definitions=[]
    for key in ("K2_MAX_N","K2_MAX_M","K2_MAX_NP","K2_MAX_VECS","LAN_M","LAN_KEEP"):
        line,=[v for v in src.splitlines() if v.startswith("#define "+key+" ")]
        src=replace(src,line,"")
        definitions.append(line)
    for key in ("g_k2_Q","g_k2_x","g_k2_Y","g_k2_Z","g_t10_ftab","g_v8_sl_bits"):
        src=replace(src,declaration(src,key),"")
    options=f"#define V16_OFFSETS {offsets}\n#define V16_KEEP_PLAIN {dense}\n"
    src=replace(src,declaration(src,"g_s2m_ftab"),options+"\n".join(definitions)+
                "\n"+(HERE/"phase_store.h").read_text())
    plain=section(src,"static void k2_matvec_int(","static uint32_t k2_orient_and_score_evec")
    src=replace(src,plain,(HERE/"phase_product.h").read_text()+"\n"+(plain if dense else ""))
    exact=section(src,"static void k2_matvec_exact3p_int(","static void lan_jacobi_int")
    src=replace(src,exact,"")
    src=ritz.four(src,"""            for (uint32_t i = 0U; i < Np; i++) g_k2_x[i] = (int32_t)g_k2_Q[j][i] * 4;
            k2_matvec_exact3p_int(n_vars, g_k2_x, g_k2_y);""",
            "            v16_exact(n_vars,v16_row(j),g_k2_y);")
    src=ritz.four(src,"v16_project(g_k2_Q,V,","v16_project(V,")
    src=ritz.four(src,"v16_extract(g_k2_Q,g_k2_x,","v16_extract(g_k2_x,")
    src,reads=re.subn(r"g_k2_Q\[([^\]]+)\]",r"v16_row(\1)",src)
    require(reads==22 and "g_k2_Q" not in src,"Basis readers")
    return replace(src,'#include "ritz.h"',project())


def source(method):
    wrapper=pin(WRAPPER,CONTROL["full_source_sha256"][WRAPPER.name])
    if method in METHODS:
        wrapper=replace(wrapper,"    if (op <= 4U) {",ritz.ADMISSION.replace("op==14U","op==11U || op==14U")+
                        "    if (op <= 4U) {")
        wrapper=replace(wrapper,"        return count <= 160U && pos + 4U + ((count + 3U) & ~3U) + tail <= len;",
                        TABLE_CHECK)
    return replace(wrapper,'#include "../'+LEGACY.name+'"',legacy(method))


def compiler(method):
    body=source(method)
    ritz.compile_unit(body)
    opts=[x for x in ritz.flags() if x!="-Werror"]
    job=subprocess.run(["gcc","-pipe",*opts,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=body,
                       text=True,capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=140)
    symbols={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",job.stdout)}
    frames={}
    for part in job.stderr.split("In function ")[1:]:
        name=part.splitlines()[0].split("'")[1]
        value=re.search(r"stack usage (?:is|might be) (\d+) bytes",part)
        if value:
            frames[name]=int(value[1])
    require("run_op_wall4_thick_lanczos" in frames and len(symbols)>110,"Compiler report")
    if method in METHODS:
        require(symbols["v16_store"]==9715680 and not any(k in symbols for k in
                ("g_s2m_ftab","g_v8_sl_bits","g_t10_ftab","g_k2_Q","g_k2_x","g_k2_Y","g_k2_Z","g_k2_evecs")),
                "Storage not shared")
    return dict(source=digest(body.encode()),assembly=digest(job.stdout.encode()),symbols=symbols,
                static_bytes=sum(symbols.values()),frames=frames)
