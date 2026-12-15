"""Evaluate the guest stream primitives at compile time against independent answers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: test the streaming digest, packet selection and wire packing before boot
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: one rolling block over a serialized OP57 or OP18 transcript
TAPE-NATIVE LOOP: verify the seal covering every byte of replayed tape closure evidence
REPRO: python3 -B v16/check_stream.py with --comparison pointing at the revision comparison run
HARDWARE DEPENDENCY: none
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "holo_qemu_unified_4pillar_vm_v10.c"
HEADER = HERE / "seal_stream.h"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def common():
    old = LEGACY.read_bytes()
    if sha(old) != "b6717206614077cbc2c3a525331286d839fda68f3e7bdc67878e8c220549db5f":
        raise ValueError("Verify the compressor against the new legacy source")
    s = old.decode()
    compressor = s[s.index("static const uint32_t SHA256_K"):s.index("static void sha256_bytes")]
    # Change only storage qualifiers so the C++20 evaluator can run the
    # original C expressions at compile time. No object or executable is made.
    code = "#include <stdint.h>\n"+compressor+HEADER.read_text()
    return re.sub("^static ", "static constexpr ", code, flags=re.MULTILINE)


def array(name, values, kind="uint8_t"):
    return f"constexpr {kind} {name}[] = {{"+",".join(map(str,values))+"};\n"


def evaluate(source):
    subprocess.run(["nice","-n","15","ionice","-c","3","g++","-pipe","-m32","-std=c++20",
                    "-ffreestanding","-Wall","-Wextra","-Werror","-fsyntax-only",
                    "-fconstexpr-ops-limit=80000000","-fconstexpr-cache-depth=1","-x","c++","-"],
                   input=source, text=True, check=True, timeout=120)


def check(data, lengths):
    src = common()+array("msg",data)+r"""
constexpr bool match(unsigned n, const uint8_t expected[32]) {
    V16Seal s={};
    s.eligible=1;
    seal_init(&s);
    for (unsigned i=0; i<n; ++i) seal_add(&s,msg[i]);
    seal_close(&s);
    if (s.active || s.eligible) return false;
    for (unsigned i=0; i<32; ++i) if (s.block[i]!=expected[i]) return false;
    return true;
}
static_assert(sizeof(V16Seal)==104U);
"""
    for n in lengths:
        src += array(f"hash{n}",hashlib.sha256(data[:n]).digest())
        src += f"static_assert(match({n},hash{n}));\n"
    evaluate(src)


def packing():
    witness = [0,1,65520,256,257,518,4020,19483]
    selected = hashlib.sha256(b"independent test bytes").digest()
    result = struct.pack("<B8H32s", 9, *witness, selected)
    src = common()+array("solution",witness,"uint32_t")+array("selected",selected)+array("expected",result)
    evaluate(src+r"""
constexpr bool pack_test() {
    uint8_t data[49]={};
    seal_pack(data,9,solution,selected);
    for (unsigned i=0; i<sizeof data; ++i) if (expected[i]!=data[i]) return false;
    return true;
}
constexpr bool shape_test() {
    uint8_t data[4+16*5992]={};
    data[0]=16;
    for (unsigned i=0; i<16; ++i) {
        data[4+i*5992]=57;
        data[8+i*5992]=5984&255;
        data[9+i*5992]=5984>>8;
    }
    if (!seal_eligible(18,1,data,sizeof data) || !seal_eligible(57,1,data,5984)) return false;
    if (seal_eligible(18,0,data,sizeof data) || seal_eligible(18,1,data,sizeof data-1)) return false;
    if (seal_eligible(44,1,data,sizeof data) || seal_eligible(57,1,data,5983)) return false;
    for (unsigned i=0; i<16; ++i) {
        unsigned off=4+i*5992;
        data[off]=42;
        if (seal_eligible(18,1,data,sizeof data)) return false;
        data[off]=57;
        data[off+4]^=1;
        if (seal_eligible(18,1,data,sizeof data)) return false;
        data[off+4]^=1;
    }
    data[0]=17;
    if (seal_eligible(18,1,data,sizeof data)) return false;
    data[0]=0;
    return !seal_eligible(18,1,data,4);
}
static_assert(pack_test());
static_assert(shape_test());
""")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comparison", type=Path)
    args = p.parse_args()
    packing()
    lengths = [0,1,54,55,56,57,63,64,65,119,120,127,128,129,255,256,257,1024,4095]
    check(bytes((i*17+137) % 256 for i in range(max(lengths))), lengths)
    receipt = dict(padding_lengths=lengths, packing=True, packet_shapes=True)
    if args.comparison:
        rows = json.loads((HERE/"revision_comparison.json").read_text())["trials"]
        row = rows[0]
        raw = (args.comparison/"v16"/"boots"/f'comparison_{row["seed"]}.serial.txt').read_bytes()
        if sha(raw) != row["rows"]["v16"]["serial_sha256"][0]:
            raise ValueError("Unverified transcript")
        check(raw, [len(raw)])
        receipt.update(comparison_bytes=len(raw), serial_sha256=sha(raw))
    receipt.update(sources={f.name:sha(f.read_bytes()) for f in (Path(__file__), LEGACY, HEADER)},
                   scope="Compile-time evaluation of C expressions with C++20 constexpr. No VM timing.")
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
