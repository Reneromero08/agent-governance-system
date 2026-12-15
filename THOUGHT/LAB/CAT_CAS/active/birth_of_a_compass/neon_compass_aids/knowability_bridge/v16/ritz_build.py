"""Construct the optional in-place Ritz restart from the frozen legacy unit.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: remove the extra eight-row array without losing the original integer projection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite workspace reuse, no general space theorem
CARRIER: catalytic_tape
GEOMETRY: 36 basis rows and eight retained rows per restart on the native guest
TAPE-NATIVE LOOP: preserve the computed steering inputs and the existing borrow and restore path
REPRO: python3 -B v16/ritz_build.py
HARDWARE DEPENDENCY: none for compilation
"""

import hashlib
import json
import os
import re
import subprocess
from seal_build import HERE, D, CONTROL, compile_unit, flags, pin, replace

LEGACY = HERE.parent/"holo_qemu_unified_4pillar_vm_v10.c"
WRAPPER = D/"v11_legacy_ops.c"
RANK = "        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {"
SAVED = "            memcpy(g_k2_Q[rk], g_k2_evecs[rk], Np * sizeof(int16_t));"
ADMISSION = """    if (op==14U || op==22U || op==24U || op==29U || op==40U) {
        uint32_t vars=rd_u32(pay), clauses=rd_u32(pay+4);
        uint32_t off=24U+(op==40U ? HOLO_CAP10_BYTES : 0U);
        if (!vars || vars>K2_MAX_N || clauses>K2_MAX_M || len<off+6U*clauses) return 0;
        for (uint32_t i=0; i<3U*clauses; ++i) {
            int32_t literal=rd_i16(pay+off+2U*i);
            if (!literal || literal< -(int32_t)vars || literal>(int32_t)vars) return 0;
        }
        return 1;
    }
"""


def original():
    return pin(LEGACY,CONTROL["full_source_sha256"][LEGACY.name])


def block(body):
    start = body.index(RANK)
    end = body.index("                g_k2_x[i] = v << 2;\n            }",start)
    return body[start:body.index("\n",body.index("            }",end))+1]


def four(source,old,new):
    if source.count(old)!=4:
        raise ValueError("Expected four pinned Lanczos consumers")
    return source.replace(old,new)


def transformed():
    legacy = original()
    declaration, = [s for s in legacy.splitlines() if s.startswith("static int16_t g_k2_evecs[")]
    legacy = replace(legacy,declaration,'#include "ritz.h"')
    legacy = four(legacy,block(legacy),"""        uint64_t ritz_norm[LAN_KEEP];
        v16_project(g_k2_Q,V,ord,Np,ritz_norm);
        for (uint32_t rk = 0U; rk < LAN_KEEP; rk++) {
            v16_extract(g_k2_Q,g_k2_x,Np,rk,ritz_norm[rk]);
""")
    legacy = four(legacy,SAVED,"            /* Rows 0..7 already hold the retained vectors. */")
    legacy = four(legacy,"(int32_t)g_k2_Q[j][i] << 2;","(int32_t)g_k2_Q[j][i] * 4;")
    # OP14 deflates a fresh basis, independently of the other four opcodes.
    for index in ("k","r"):
        legacy = replace(legacy,"g_k2_evecs["+index+"]","g_k2_Q["+index+"]")
    if "g_k2_evecs" in legacy:
        raise ValueError("Unaccounted reader")
    return legacy


def source(enabled):
    unit = pin(WRAPPER,CONTROL["full_source_sha256"][WRAPPER.name])
    if enabled:
        key = "    if (op <= 4U) {"
        unit = replace(unit,key,ADMISSION+key)
    return replace(unit,'#include "../'+LEGACY.name+'"',transformed() if enabled else original())


def compiler(enabled):
    body = source(enabled)
    compile_unit(body)
    options = [x for x in flags() if x!="-Werror"]
    job = subprocess.run(["nice","-n","15","ionice","-c","3","gcc","-pipe",*options,
                          "-Wstack-usage=1","-S","-o","-","-x","c","-"],input=body,text=True,
                         capture_output=True,check=True,cwd=HERE,env=dict(os.environ,LC_ALL="C"),timeout=120)
    symbols = {k:int(v) for k,v in re.findall(r"\.comm\s+(\w+),(\d+)",job.stdout)}
    arrays = {k:v for k,v in symbols.items() if k in ("g_k2_Q","g_k2_evecs")}
    selected = ("wall4_thick_lanczos","wall4_softsign_ylan","wall4_sky_softsign",
                "holo_cross_wall_sat","v16_project","v16_extract")
    stack = {}
    for row in job.stderr.split("In function ")[1:]:
        for key in selected:
            if key in row.splitlines()[0]:
                usage = re.search(r"stack usage (?:is|might be) (\d+) bytes",row)
                if usage:
                    stack[key]=int(usage[1])
    return dict(source_sha256=hashlib.sha256(body.encode()).hexdigest(),arrays=arrays,
                stack_estimates=stack)


if __name__=="__main__":
    print(json.dumps(dict(original=compiler(False),candidate=compiler(True)),sort_keys=True,indent=2))
