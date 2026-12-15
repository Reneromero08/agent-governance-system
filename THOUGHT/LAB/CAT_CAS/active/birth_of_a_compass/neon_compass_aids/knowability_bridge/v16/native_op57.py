"""Run the pinned OP57 numerical leaf on native word arrays with a bounded byte receiver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare complete arithmetic callbacks and raw reply bytes to guest evidence
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words in each of the primary and diagnostic arrays
TAPE-NATIVE LOOP: initialize, verify full receipt, compare both arrays including the protected suffix
REPRO: repository Python -B -W error v16/native_op57.py
HARDWARE DEPENDENCY: x86-64 Linux and libLLVM 21.1
"""

import ctypes as c
import hashlib
import json
from pathlib import Path
import struct
import time

import seal
from native_math import MathUnit, HERE, PTR, U32, U8, digest
from reversible import require, tape_words
from seal_build import CONTROL, PLUGIN, D, pin, replace

AUDIT=HERE.parent/"audit_v15_1"
FOCUS=json.loads((AUDIT/"guarded_feedback_receipt.json").read_bytes())


def historical():
    """Load only the old OP57 source. Verify the entire revision 2 input."""
    old=pin(AUDIT/"hardening_receipt.json","76bcb86a5619430535465f79c32deffe962aff52795e6aa1a37fbf80b72c5c84")
    body=guarded()
    for start,end in (("/* Guarded inference","/* One bad equation"),
                      ("    P57Guard guard;","    uint32_t svec[16]"),
                      ("    p57_emit_guard(&guard);",r'    v11_serial_puts(",\"factored_causal')):
        require(body.count(start)==body.count(end)==1,"Revision marker drift")
        body=body[:body.index(start)]+body[body.index(end,body.index(start)):]
    require(digest(body.encode())==json.loads(old)["full_source_sha256"][PLUGIN],"Wrong revision 2")
    return body


def guarded():
    return pin(D/PLUGIN,CONTROL["full_source_sha256"][PLUGIN])


def math_services():
    name="holo_qemu_unified_4pillar_vm_v10.c"
    old=pin(HERE.parent/name,CONTROL["full_source_sha256"][name])
    header=pin(D/"holo_v11_abi.h",CONTROL["full_source_sha256"]["holo_v11_abi.h"])
    sha=old[old.index("static const uint32_t SHA256_K"):old.index("/* ---------- Multiboot v1")]
    lut=old[old.index("static const int16_t SIN_Q15_LUT"):old.index("static inline int32_t q_exp_neg_q15")]
    trig=old[old.index("static inline int32_t q_cos_q15"):old.index("#define EB_S 10U")]
    return header+"\n"+sha+lut+trig+r"""
#undef HOLO_V11_TAPE_ADDR
#undef HOLO_V11_KILL_ADDR
static volatile uint32_t *primary, *diagnostic;
#define HOLO_V11_TAPE_ADDR ((uintptr_t)primary)
#define HOLO_V11_KILL_ADDR ((uintptr_t)diagnostic)
static uint8_t *sink;
static uint32_t pos, cap, completed, overrun, routed;
static void write_byte(uint8_t b) {
    if (pos>=cap) { overrun=1; return; }
    sink[pos++]=b;
}
int v11_get_in_pipeline(void) { return routed; }
int v11_mb_magic_is_ok(void) { return 1; }
void v11_leaf_complete(void) { ++completed; }
int32_t v11_q_cos_q15(int32_t r) { return q_cos_q15(r); }
int32_t v11_q_sin_q15(int32_t r) { return q_sin_q15(r); }
void v11_sha256_bytes(const uint8_t *p, uint32_t n, uint8_t out[32]) { sha256_bytes(p,n,out); }
int v11_sha_eq(const uint8_t a[32], const uint8_t b[32]) { return sha_eq(a,b); }
void v11_serial_putc(char b) { write_byte((uint8_t)b); }
void v11_serial_puts(const char *s) { while (*s) v11_serial_putc(*s++); }
void v11_serial_put_sha(const uint8_t hash[32]) {
    static const char hex[]="0123456789abcdef";
    for (unsigned i=0; i<32; ++i) {
        v11_serial_putc(hex[hash[i]>>4]);
        v11_serial_putc(hex[hash[i]&15]);
    }
}
void v11_serial_put_u32(uint32_t v) {
    char buf[10];
    unsigned n=0;
    do { buf[n++]=(char)('0'+v%10); v/=10; } while (v);
    while (n) v11_serial_putc(buf[--n]);
}
void v11_emit_json_begin(void) { v11_serial_puts(routed?"STAGE_JSON_BEGIN\n":"QEMU_JSON_BEGIN\n"); }
void v11_emit_json_end(void) { v11_serial_puts(routed?"\nSTAGE_JSON_END\n":"\nQEMU_JSON_END\n"); }
"""


def plugin(body):
    code=body.split("void v11_register_plugin_factored_neural_patch",1)[0]
    return replace(code,'#include "holo_v11_abi.h"','')


def source(body):
    return math_services()+plugin(body)+r"""
int host_op57(volatile uint32_t *t, volatile uint32_t *d, const uint8_t *p, uint32_t n,
              const uint8_t *bind, uint8_t *out, uint32_t limit, uint32_t *commits) {
    if (n<64) return -1;
    primary=t; diagnostic=d; sink=out; cap=limit;
    pos=completed=overrun=routed=0;
    run_op_factored_neural_patch(t,d,p+64,n-64,bind,bind+32,p+24,n,bind+64);
    *commits=completed;
    return overrun ? -1:(int)pos;
}
"""


def packet(op,payload,seed,name):
    obj=dict(schema_version="1.4.0",tag=name,opcode=op,payload_bytes=len(payload))
    tag=hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).digest()
    return struct.pack("<8sIIII32sII",b"HOLO140\0",1,op,1,len(payload),tag,seed,0)+payload


def tapes(seed):
    values=tape_words(seed)
    t=struct.pack("<4096I",*values)
    d=struct.pack("<4096I",*(x^0xa5a55a5a for x in values))
    return t,d


class Call:
    def __init__(self,pkt):
        seed,=struct.unpack_from("<I",pkt,56)
        self.primary,self.diagnostic=tapes(seed)
        self.t=(U32*4096).from_buffer_copy(self.primary)
        self.d=(U32*4096).from_buffer_copy(self.diagnostic)
        self.pkt=pkt
        self.data=(U8*len(pkt)).from_buffer_copy(pkt)
        self.bind=b"".join(hashlib.sha256(p).digest() for p in (self.primary,pkt,b"abc"))
        self.out=(U8*8192)()
        self.count=U32()
        self.args=(self.t,self.d,self.data,len(pkt),self.bind,self.out,len(self.out),c.byref(self.count))

    def invoke(self,fn,success):
        begin=time.perf_counter_ns()
        size=fn(*self.args)
        elapsed=time.perf_counter_ns()-begin
        require(0<size<=len(self.out) and self.count.value==int(success),"OP57 completion")
        require(bytes(self.t)==self.primary and bytes(self.d)==self.diagnostic,"OP57 left dirty data")
        require(bytes(self.data)==self.pkt,"Mutated input packet")
        return bytes(self.out[:size]),elapsed


def function(unit):
    return unit.function("host_op57",c.c_int,PTR,PTR,PTR,U32,c.c_char_p,PTR,U32,PTR)


def common(raw):
    require(raw.startswith(b"QEMU_JSON_BEGIN\n") and raw.endswith(b"\nQEMU_JSON_END\n"),"Framing")
    d=json.loads(raw.splitlines()[1])
    d.pop("guarded_feedback",None)
    return seal.frame(d)


def focused():
    from batch_search import gf
    for label,weights in (("A",gf.diag.A),("B",gf.diag.B),("C",gf.diag.C)):
        for exposed in (False,True):
            name=f"{label}_{exposed}"
            yield name,packet(57,gf.diag.fixture(weights,gf.diag.A,expose=exposed),151,name),True
    yield "coupled",packet(57,gf.coupled(),151,"coupled"),True
    for factor in (False,True):
        name="guarded_factor_range" if factor else "guarded_dense_range"
        yield name,packet(57,gf.large(factor),151,name),False


def main():
    expected=FOCUS["packet_serial"]
    records={}
    with MathUnit(source(historical())) as old, MathUnit(source(guarded())) as new:
        control,actual=function(old),function(new)
        for name,pkt,ok in focused():
            require(digest(pkt)==expected[name][0],"Check fixture "+name)
            job=Call(pkt)
            raw,_=job.invoke(actual,ok)
            require(digest(raw)==expected[name][1],"Guest byte mismatch "+name)
            if ok:
                seal.verify_raw(pkt,raw)
                ancient,_=job.invoke(control,True)
                require(ancient==common(raw),"Changed historical result")
            records[name]=dict(packet=digest(pkt),serial=digest(raw),accepted=ok)
        print(json.dumps(dict(scope="Native callback, per-byte receiver, signed and range inputs",
            compiler_output=dict(revision2=old.assembly_sha256,guarded=new.assembly_sha256),
            focused=records,sources={p.name:digest(p.read_bytes()) for p in
                (Path(__file__),HERE/"native_math.py",HERE/"seal.py",AUDIT/"guarded_feedback_receipt.json",
                 AUDIT/"guarded_regression_receipt.json",AUDIT/"hardening_receipt.json")}),
            indent=2,sort_keys=True))


if __name__=="__main__":
    main()
