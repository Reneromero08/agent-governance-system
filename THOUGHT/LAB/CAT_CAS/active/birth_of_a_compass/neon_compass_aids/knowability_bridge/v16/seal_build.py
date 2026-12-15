"""Build an opt-in OP57 seal on the first verified V16 serial parent.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: stream a commitment to all serializers while retaining actual numerical results
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: guest COM1, 4000 work words and 104 bytes of persistent seal state
TAPE-NATIVE LOOP: run the pinned computation, recover, restore and bind its exact transcript
REPRO: python3 -B v16/seal_build.py --syntax
HARDWARE DEPENDENCY: none for compilation
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
D = HERE.parent/"v11_modular_core"
PLUGIN = "plugin_factored_neural_patch.c"
CORE = "v11_core_registry.c"
CONTROL = json.loads((HERE.parent/"audit_v15_1/guarded_regression_receipt.json").read_text())
SERIAL = json.loads((HERE/"serial_verification.json").read_text())
CALLS = '#define V16_SEAL_CALLER\n#include "seal_calls.h"\n'


def pin(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Recheck the changed source {path.name}")
    return raw.decode()


def replace(text, marker, new):
    if text.count(marker) != 1:
        raise ValueError(f"Source marker changed at {marker}")
    return text.replace(marker, new)


def work_check():
    body = pin(D/CORE, CONTROL["full_source_sha256"][CORE])
    original = """    v11_sha256_bytes((const uint8_t *)tape, HOLO_V11_WORK_BYTES, result->work_sha);
    result->dirty = !v11_sha_eq(work_sha, result->work_sha);"""
    body = replace(body, original, "    v16_confirm_work(tape, work_sha, result);")
    marker = "int v11_execute_stage("
    return replace(body, marker, '#define V16_SCAN 1\n#include "compare_work.h"\n'+marker)


def registry():
    body = work_check()
    marker = "    uint32_t s = hdr.tape_seed;"
    body = replace(body, marker, "    v16_arm(hdr.opcode,hdr.flags,pay,hdr.payload_bytes);\n"+marker)
    marker = "    while ((v11_inb(0x3F8 + 5) & 0x40U) == 0U) {}"
    return CALLS+replace(body, marker, "    v16_finish();\n"+marker)


def plugin(fault=None):
    body = pin(D/PLUGIN, CONTROL["full_source_sha256"][PLUGIN])
    if fault is not None:
        body = fault(body)
    # Only a successful OP57 emits a result. Calls before the first success
    # retain their original diagnostics. Late refusals cannot seal a full frame.
    marker = "    int restored = v11_sha_eq(sha_before, sha_after);"
    return CALLS+replace(body, marker, marker+"\n    v16_result(guard.fallback,p_sol,guard.sequence);")


def flags():
    host = pin(HERE.parent/"unite_4pillars_grand_v15_1.py", CONTROL["runner_sha256"])
    options, = [ast.literal_eval(node.value) for node in ast.parse(host).body
                if isinstance(node,ast.Assign) and getattr(node.targets[0],"id","") == "CFLAGS_V151"]
    return [*options, "-I", D, "-I", HERE, "-DV16_BURST=16"]


def compile_unit(data, out=None):
    mode = ["-fsyntax-only"] if out is None else ["-c","-o",out]
    subprocess.run(["gcc","-pipe",*flags(),*mode,"-x","c","-"], input=data, text=True, check=True)


def units():
    for name in ("v11_legacy_ops.c", "holo_v11_abi.h"):
        pin(D/name, CONTROL["full_source_sha256"][name])
    pin(HERE.parent/"holo_qemu_unified_4pillar_vm_v10.c",
        CONTROL["full_source_sha256"]["holo_qemu_unified_4pillar_vm_v10.c"])
    for receipt,names in (("serial_receipt", ["serial_guest.c"]), ("stage_receipt", ["compare_work.h"])):
        sources = json.loads((HERE/(receipt+".json")).read_text())["sources"]
        for name in names:
            pin(HERE/name, sources[name])
    return {"v11_core_registry.o":registry(), "plugin_factored_neural_patch.o":plugin(),
            "v11_legacy_ops.o":'#include "seal_guest.c"\n'}


def build(run, base, parent):
    import stage_search as st
    if (base["elf_sha256"] != CONTROL["build"] or st.sha(parent.read_bytes()) != SERIAL["images"]["native"]
            or SERIAL["burst"] != "16" or st.registry(SERIAL["stage"],False) != work_check()):
        raise ValueError("Seal parent drift")
    dest = run/"sealed"
    dest.mkdir()
    for name, data in units().items():
        compile_unit(data,dest/name)
    return st.link(run, base["source_sha256"],dest/"v11_core_registry.o",dest/"guest.elf",overrides=dest)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--syntax", action="store_true", help="Check the three exact inputs without files")
    args = options.parse_args()
    if args.syntax:
        for name, data in units().items():
            compile_unit(data)
            print("PASS",name,hashlib.sha256(data.encode()).hexdigest())
    else:
        import serial_search as uart
        root = uart.h.prepare_run()
        base = uart.h.compile_vm_v151(root)
        parent = uart.build(root, base, SERIAL["burst"])
        elf = build(root, base, parent)
        print("Experimental image",elf,hashlib.sha256(elf.read_bytes()).hexdigest())
