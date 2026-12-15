"""Specialize only the verified registry in the compiler input.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: replace the full per-stage rollback image on a known seeded tape
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded compressible initialization, no arbitrary-tape space claim
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, eight mutable bus words, 88 reserved words
TAPE-NATIVE LOOP: check entry, execute, compare, restore on failure and verify readback
REPRO: python3 -B v16/seed_build.py
HARDWARE DEPENDENCY: none for compilation
"""

import hashlib
import json
import re
import subprocess
from seal_build import CONTROL, CORE, D, HERE, compile_unit, flags, pin, replace


def registry():
    code = pin(D/CORE,CONTROL["full_source_sha256"][CORE])
    code = replace(code, """/* Kernel-private shadow copy for fail-closed dirty-stage rollback (16 KB BSS) */
static uint32_t g_v11_stage_snapshot[HOLO_V11_TAPE_CELLS];""", '#include "seed_restore.h"')
    code = replace(code,"    uint32_t s = hdr.tape_seed;",
                   "    uint32_t s = hdr.tape_seed;\n    v16_tape_seed = s;")
    code = replace(code, """    for (uint32_t i=0; i<HOLO_V11_TAPE_CELLS; ++i) g_v11_stage_snapshot[i] = tape[i];""",
"""    const uint32_t seed = v16_tape_seed;
    uint32_t live_bus[HOLO_V11_BUS_WORDS];
    if (v16_differences(tape, seed)) {
        result->dirty = result->refused = 1;
        result->bus_violation = 0;
        v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
        return 0;
    }
    for (uint32_t b=0; b<HOLO_V11_BUS_WORDS; ++b) live_bus[b] = tape[HOLO_V11_BUS_BASE + b];""")
    code = replace(code, """    v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
    result->dirty = !v11_sha_eq(work_sha, result->work_sha);""",
"""    uint32_t changes = v16_differences(tape, seed);
    result->dirty = changes != 0U;
    if (changes & 1U) v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
    else c_memcpy(result->work_sha, work_sha, 32U);""")
    code = replace(code,"tape[idx] != g_v11_stage_snapshot[idx]","tape[idx] != live_bus[b]")
    code = replace(code, """    /* The 88 words above the bus are neither scratch nor communication. */
    for (uint32_t i=HOLO_V11_BUS_BASE+HOLO_V11_BUS_WORDS; i<HOLO_V11_TAPE_CELLS; ++i)
        if (tape[i] != g_v11_stage_snapshot[i]) result->dirty = 1;
""","")
    code = replace(code, """    for (uint32_t i=0; i<HOLO_V11_TAPE_CELLS; ++i) tape[i] = g_v11_stage_snapshot[i];""",
                   "    if (!v16_rebuild(tape,seed,live_bus)) result->dirty = 1;")
    if "g_v11_stage_snapshot" in code:
        raise ValueError("Old snapshot dependency")
    return code


def measure(source):
    compile_unit(source)
    # Assembly travels on stdout. Request frame diagnostics on a second
    # compile only after the unchanged -Werror production flags have passed.
    options = [x for x in flags() if x!="-Werror"]
    job = subprocess.run(["gcc","-pipe",*options,"-Wstack-usage=1","-S","-o","-","-x","c","-"],
                         input=source,check=True,capture_output=True,text=True,cwd=HERE)
    asm = job.stdout
    labels = {name:int(size) for name,size in re.findall(r"\.comm\s+(\w+),(\d+)",asm)}
    relevant = {k:v for k,v in labels.items() if k in ("v16_tape_seed","g_v11_stage_snapshot")}
    report = job.stderr.split("In function ",1)[-1]
    row, = [r for r in report.split("In function ") if "v11_execute_stage" in r]
    stack = re.search(r"stack usage (?:is|might be) (\d+) bytes",row)
    if not stack:
        raise ValueError(row[:350])
    return dict(registry_input_sha256=hashlib.sha256(source.encode()).hexdigest(),
                rollback_objects=relevant,stage_stack_bytes=int(stack[1]))


if __name__ == "__main__":
    print(json.dumps(dict(stock=measure(pin(D/CORE,CONTROL["full_source_sha256"][CORE])),
                          seeded=measure(registry())),indent=2,sort_keys=True))
