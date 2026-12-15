"""Measure the 32-bit legacy workspace of six unlinked compiler inputs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: account for the complete shared allocation and all surviving symbols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: compiler symbol and frame counts, pending guest replay
CARRIER: catalytic_tape
GEOMETRY: 36 rows of 134940 signed words and the existing tape and rollback areas
TAPE-NATIVE LOOP: retain all original tape bindings, readbacks, restoration and recovery code
REPRO: repository Python -B -W error v16/phase_preflight.py
HARDWARE DEPENDENCY: GCC 32-bit compiler
"""

import json
from pathlib import Path
import subprocess
import time

import phase_build as build
from phase_build import HERE,require,digest,METHODS

FILES=("phase_build.py","phase_product.h","phase_store.h","ritz_build.py","ritz.h","ritz_receipt.json")
NAMES=("r2","ritz",*METHODS)
BANK=("g_k2_Q","g_k2_evecs","g_k2_x","g_k2_Y","g_k2_Z","g_t10_ftab","g_s2m_ftab","g_v8_sl_bits")


def validate(layouts):
    base=layouts["r2"]["symbols"]
    ritz=layouts["ritz"]["symbols"]
    require(set(layouts)==set(NAMES) and all(k in base for k in BANK),"Baseline symbols")
    require({k:v for k,v in base.items() if k!="g_k2_evecs"}==ritz,"Original Ritz baseline drift")
    unrelated={k:v for k,v in base.items() if k not in BANK}
    for name,layout in layouts.items():
        require(layout["static_bytes"]==sum(layout["symbols"].values()),"Symbol count "+name)
        if name in METHODS:
            expected=dict(unrelated,v16_store=base["g_k2_Q"])
            if METHODS[name][0]:
                expected["v16_offset"]=4*520
            require(layout["symbols"]==expected,"Unexpected symbol change "+name)


def run():
    layouts={}
    clocks={}
    for k in NAMES:
        t=time.perf_counter_ns()
        layouts[k]=build.compiler(k)
        clocks[k]=time.perf_counter_ns()-t
    validate(layouts)
    files=[Path(__file__),build.LEGACY,build.WRAPPER,*(HERE/f for f in FILES)]
    return dict(scope="Unlinked 32-bit compiler symbols and stack diagnostics. No boot or timing proof.",
                compiler=subprocess.check_output(["gcc","--version"],text=True).splitlines()[0],
                layouts=layouts,preflight_ns=clocks,sources={p.name:digest(p.read_bytes()) for p in files})


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
