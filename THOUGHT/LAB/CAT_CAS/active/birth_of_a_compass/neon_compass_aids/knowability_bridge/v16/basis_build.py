"""Generate the lower-space legacy leaf set and its positive completion rule.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile both basis formats and the explicit completion gate for the four restart consumers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/basis_build.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import ctypes as c
import json
import os
import re
import subprocess

import check_phase as phase
from check_phase import native,op,digest,require,HERE,WINNER
from native_phase import b,MathUnit,PTR,U32,replace,section
from research import read
import seal_build as build

METHODS=("prefix","prefix_tiles","bitmap","bitmap_tiles","bitmap_patch","prefix_pair","bitmap_pair")
CODES=(22,24,29,40)
NAMES=("wall4_thick_lanczos","wall4_softsign_ylan","wall4_sky_softsign","holo_cross_wall_sat")
PRIOR=read("phase_preflight")["layouts"]
HOST="""
static unsigned bk_committed;
static void v11_leaf_complete(void) { ++bk_committed; }
unsigned basis_committed(void) { return bk_committed; }
unsigned basis_size(void) { return sizeof(v16_store); }
"""
FAIL=r"""
    return;
bk_failed:
@RESET@    emit_json_begin();
    serial_puts("{\"error\":\"invalid_lanczos_basis\"}");
    emit_json_end();"""
START="""    if (!bk_write(0,Np,g_k2_x,sh0,inv0)) goto bk_failed;"""
MID="""            const int16_t *current=bk_read(j,Np);
            if (!bk_checked(j,Np,current)) goto bk_failed;
            v16_exact(n_vars,current,g_k2_y);
            uint64_t d_jj=0;
            for (uint32_t i=0;i<Np;++i) d_jj+=(uint64_t)((int64_t)g_k2_y[i]*current[i]);
            T[j][j]=(int32_t)(d_jj>>22);
            if (!bk_orthogonalize(j,Np,g_k2_y)) goto bk_failed;
"""
AUTO="""    if (m->opcode <= 40U && m->opcode!=22U && m->opcode!=24U &&
        m->opcode!=29U && m->opcode!=40U) v11_leaf_complete();"""


def core():
    src=build.pin(build.D/build.CORE,build.CONTROL["full_source_sha256"][build.CORE])
    return replace(src,"    if (m->opcode <= 40U) v11_leaf_complete();",AUTO)


def source(method,host=False,observer="",change=None):
    require(WINNER=="offsets","Unreviewed phase layout")
    prior=(native.source if host else b.source)(WINNER)
    expected=read("check_phase")["images"][WINNER] if host else PRIOR[WINNER]
    require(digest(prior.encode())==expected["source"],"Basis parent")
    code=(HERE/"basis_store.h").read_text()
    # The host wrapper isolates libc names but the storage header uses none.
    src=replace(prior,(HERE/"phase_store.h").read_text(),
                "#define BK_METHOD "+str(METHODS.index(method))+"\n"+code)
    api=HOST if host else "void v11_leaf_complete(void);\n"
    src=replace(src,b.project(),api+observer+(HERE/"basis_codec.h").read_text()+
                "\n"+(HERE/"basis_pair.h").read_text())
    if host:
        src=replace(src,"    host_primary=t; host_diag=d;","    bk_committed=0;\n    host_primary=t; host_diag=d;")
    src=replace(src,"v16_row(r)[i] = (int16_t)v;","BK_BANK.low.deflated[r][i] = (int16_t)v;")
    src=replace(src,"const int16_t *ek = v16_row(k);","const int16_t *ek = BK_BANK.low.deflated[k];")
    four=b.ritz.four
    initial,={s for s in src.splitlines() if "v16_row(0)[i] =" in s}
    src=four(src,initial,START)
    body=section(src,"            v16_exact(n_vars,v16_row(j),g_k2_y);","            uint64_t bn2 = 0ULL;")
    src=four(src,body,MID)
    start=src.index("                    v16_row(j + 1U)[i]")
    a=src.rindex("                for (uint32_t i = 0U; i < Np; i++) {",0,start)
    z=src.index("            } else {",start)
    src=four(src,src[a:z],"                if (!bk_write(j+1U,Np,g_k2_y,sh,inv)) goto bk_failed;\n")
    src=four(src,"        v16_project(V,ord,Np,ritz_norm);",
             "        if (!bk_project(V,ord,Np,ritz_norm)) goto bk_failed;")
    src=four(src,"            v16_extract(g_k2_x,Np,rk,ritz_norm[rk]);",
             "            if (!bk_extract(g_k2_x,Np,rk,ritz_norm[rk])) goto bk_failed;")
    src=four(src,"        for (uint32_t i = 0U; i < Np; i++) v16_row(LAN_KEEP)[i] = (int16_t)g_k2_y[i];",
             "        if (!bk_write(LAN_KEEP,Np,g_k2_y,0,1024U)) goto bk_failed;")
    require("v16_row" not in src,"Unconverted row")
    for k,name in enumerate(NAMES):
        i=src.index("static void run_op_"+name+"(")
        j=src.index("\n}",i)
        require(src[:j].endswith("emit_json_end();"),"Commit point")
        reset="    g_cav_ntemps=4U; g_ylan_top_k=3U; g_ylan_raw_cap=345U;\n" if k>=2 else ""
        src=src[:j]+"\n    v11_leaf_complete();"+FAIL.replace("@RESET@",reset)+src[j:]
    return change(src) if change else src


def assembly(src):
    build.compile_unit(src)
    flags=[v for v in build.flags() if v!="-Werror"]
    run=subprocess.run(["gcc","-pipe",*flags,"-Wstack-usage=1","-S","-o","-","-x","c","-"],input=src,
                      capture_output=True,text=True,check=True,env=dict(os.environ,LC_ALL="C"),cwd=HERE,timeout=120)
    asm=run.stdout
    require(not re.search(r"\b(?:call|jmp)\s+__\w+|%(?:[xyz]mm|mm)\d",asm),"Freestanding code")
    objects={k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",asm)}
    frames={}
    for f in run.stderr.split("In function ")[1:]:
        name=f.splitlines()[0].split("'")[1]
        stack=re.search(r"stack usage (?:is|might be) (\d+) bytes",f)
        if stack:
            frames[name]=int(stack[1])
    require(frames and max(frames.values())<65536,"Stack estimate")
    return dict(source=digest(src.encode()),assembly=digest(asm.encode()),symbols=objects,
                static_bytes=sum(objects.values()),frames=frames)


def layout(method):
    obj=assembly(source(method))
    previous=dict(PRIOR[WINNER]["symbols"])
    previous["v16_store"]=size(method)
    require(obj["symbols"]==previous and all("run_op_"+n in obj["frames"] for n in NAMES),"Array manifest")
    return obj


def size(method):
    bitmap=method.startswith("bitmap")
    side=8+(16640+4217*4 if bitmap else 18248)
    return 29*134940+8*side+9*134940+max(28*side,4*134940)


class Candidate:
    def __init__(self,stack,method,observer="",change=None):
        self.method=method
        self.unit=unit=stack.enter_context(MathUnit(source(method,True,observer,change)))
        self.info=dict(source=unit.source_sha256,assembly=unit.assembly_sha256)
        self.entry=(unit.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR),
                    unit.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32),unit.function("poison",None,U32))
        self.done=unit.function("basis_committed",U32)
        require(unit.function("basis_size",U32)()==size(method),"Host layout")

    def invoke(self,job):
        result=job.invoke(self.entry)
        require(self.done()==int(job.code in CODES),"Missing or duplicate completion")
        return result


if __name__=="__main__":
    print("Registry",assembly(core())["static_bytes"])
    for variant in METHODS:
        print(variant,layout(variant)["static_bytes"])
