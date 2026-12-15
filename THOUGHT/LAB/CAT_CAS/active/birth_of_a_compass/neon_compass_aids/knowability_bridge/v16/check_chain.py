"""Compile the optional R601 guest and evaluate its callbacks with checked I/O stubs.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: control recovered values, output serialization, no-result failures and tape equality
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 work words with a protected 96-word suffix
TAPE-NATIVE LOOP: compare borrowed words, stream the trace and verify each result byte
REPRO: python3 -B v16/check_chain.py
HARDWARE DEPENDENCY: none
"""

import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import check_stream
from check_reversible import evaluate
from reversible import HERE, payload, require
from seal_build import flags
import verify_chain as vc


def instructions(fault):
    data = vc.source(fault)
    command = ["nice","-n","15","ionice","-c","3","gcc","-pipe",*flags(),"-x","c","-S","-o","-","-"]
    asm = subprocess.check_output(command,input=data,text=True,timeout=120)
    require("r60_leaf:" in asm and "v11_register_external_modules:" in asm,"Missing callback")
    return dict(source_sha256=vc.sha(data.encode()),assembly_sha256=vc.sha(asm.encode()))


def stub(fault):
    unit = vc.unit(fault).split("void v11_register_external_modules",1)[0]
    unit = re.sub('^#include ".*"$', "", unit, flags=re.MULTILINE).replace("volatile ","")
    unit = unit.replace("_Static_assert","static_assert")
    unit = re.sub("^static ", "static constexpr ", unit, flags=re.MULTILINE)
    code,leaf = unit.split("static constexpr void r60_leaf(")
    cast = "v11_sha256_bytes((const uint8_t *)tape,extent,after);"
    require(leaf.count(cast)==1, "Changed tape digest boundary")
    leaf = leaf.replace(cast,"check_words(tape,extent,before,after);")
    return check_stream.common()+r"""
constexpr uint32_t HOLO_V11_BUS_BASE=4000,HOLO_V11_WORK_BYTES=16000,HOLO_V11_TAPE_BYTES=16384;
"""+code+r"""
struct Mock {
    const uint8_t *expected;
    unsigned size, seed;
    bool routed;
    unsigned pos=0, commits=0, phase=0;
    bool ok=true;

    constexpr void v11_emit_json_begin() { ok &= phase==0; phase=1; }
    constexpr void v11_emit_json_end() { ok &= phase==1 && pos==size; phase=2; }
    constexpr void v11_leaf_complete() { ok &= phase==2; ++commits; }
    constexpr bool v11_mb_magic_is_ok() { return true; }
    constexpr bool v11_get_in_pipeline() { return routed; }
    constexpr void put(char b) {
        if (phase!=1 || pos>=size || expected[pos++]!=(uint8_t)b) ok=false;
    }
    constexpr void v11_serial_puts(const char *s) { while (*s) put(*s++); }
    constexpr void v11_serial_put_u32(uint32_t x) {
        if (x>=10) v11_serial_put_u32(x/10);
        put((char)('0'+x%10));
    }
    constexpr void v11_serial_put_sha(const uint8_t *p) {
        const char *hex="0123456789abcdef";
        for (unsigned i=0; i<32; ++i) { put(hex[p[i]/16]); put(hex[p[i]%16]); }
    }
    constexpr void check_words(uint32_t *tape,uint32_t extent,const uint8_t *before,uint8_t *after) {
        ok &= extent==(routed ? 16000U:16384U);
        unsigned z=seed;
        for (unsigned i=0; i<4096; ++i) {
            z=z*1664525U+1013904223U;
            ok &= tape[i]==z;
        }
        for (unsigned i=0; i<32; ++i) after[i]=before[i];
    }
    constexpr bool v11_sha_eq(const uint8_t *a, const uint8_t *b) {
        for (unsigned i=0; i<32; ++i) if (a[i]!=b[i]) return false;
        return true;
    }
    constexpr void r60_leaf("""+leaf+"\n};\n"


def example(blob, accepted, routed, seed):
    op = 18 if routed else 60
    body = struct.pack("<III",1,60,len(blob))+blob+bytes(-len(blob)%4) if routed else blob
    holo = hashlib.sha256(f"callback-{seed}".encode()).digest()
    packet = struct.pack("<8sIIII32sII",b"HOLO140\0",1,op,1,len(body),holo,seed,0)+body
    result = vc.reference(blob) if accepted else None
    if accepted:
        require(result==vc.reference(blob,basis=True),"Clean oracle disagreement")
    msg = vc.expected(packet,result,routed=routed)
    text = json.dumps(msg,separators=(",",":"))+"\n"
    vc.check(json.loads(text),msg)
    source = ""
    for name,data in (("data",blob or b"\0"),("packet_hash",hashlib.sha256(packet).digest()),
                      ("holo",holo),("before",bytes.fromhex(msg["sha_tape_before"])),
                      ("abc",hashlib.sha256(b"abc").digest()),("expected",text.encode())):
        source+=check_stream.array(name,data)
    source+=f"""
constexpr bool test() {{
    Mock m={{expected,sizeof expected,{seed}U,{int(routed)}}};
    unsigned z=m.seed;
    uint32_t tape[4096]={{}};
    for (unsigned i=0; i<4096; ++i) tape[i]=z=z*1664525U+1013904223U;
    m.r60_leaf(tape,nullptr,data,{len(blob)},before,packet_hash,holo,{len(packet)},abc);
    return m.ok && m.pos==m.size && m.phase==2 && m.commits=={int(accepted)};
}}
static_assert(test());
"""
    return source,vc.mutations(msg)


def main():
    report = dict(scope="32-bit GCC assembly and C++20 callback expressions with mock I/O, no VM",
                  variants={},callbacks={},mutations_rejected=0,
                  sources={name:vc.sha((HERE/name).read_bytes()) for name in (
                      "check_chain.py","check_reversible.py","check_stream.py","seal_stream.h",
                      "serial_guest.c","reversible.h","reversible_chain.h","reversible_guest.c",
                      "verify_chain.py","reversible.py","seal_build.py")})
    for fault in vc.VARIANTS:
        report["variants"][fault or "normal"]=instructions(fault)
        code = stub(fault)
        fixtures = list(vc.cases()) if not fault else [(fault,payload(9,32,17),False)]
        for i,(name,data,valid) in enumerate(fixtures):
            if not valid and not fault:
                try:
                    vc.read(data)
                except ValueError:
                    pass
                else:
                    raise AssertionError("Bad fixture accepted")
            case,rejected=example(data,valid,bool(i%2),0xa51a0000+i)
            report["mutations_rejected"]+=rejected
            report["callbacks"][name]=evaluate(code+case)
    return report


if __name__ == "__main__":
    print(json.dumps(main(),sort_keys=True,indent=2))
