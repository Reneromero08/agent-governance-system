"""Call nine pinned V10 numerical leaves without guest, UART or other devices.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compare complete solver transcripts across workspace phases and schedule permutations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: private host arrays, fixed leaf set and pinned code
CARRIER: catalytic_tape
GEOMETRY: physical guards on both sides of both 4096-word arrays and the packet
TAPE-NATIVE LOOP: recover occupied primary words, check bus effects and compare the diagnostic control
REPRO: repository Python -B -W error v16/check_phase.py
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1
"""

import ast
import ctypes as c
import hashlib
import itertools
import json
import re
import struct
import time

from native_math import HERE,MathUnit,digest,PTR,U32,U8
import native_op57 as op
import phase_build as b
from phase_build import OPS,K2,replace,require,section

require((HERE/"seal.py").samefile(op.seal.__file__),"Unexpected seal decoder")

PINS={"unite_4pillars_closed_loop_v2.py":"51f4037b6352d1a6f0ea36f768f8abe1d04ecb47dfec0e1cb804caa2bedbdf93",
      "compass_wall3_linear_s2m_50pct_clean_results.json":"bd13558041ed33c769f48ddbe72de738a438510833d4f367faff30eedebc0833",
      "unite_4pillars_grand_v3.py":"96ba994f89570762755ed9349363a87323a857d38aeaea1a0342899a15e7b661",
      "compass_wall3_sub2m_and_10ary_tree_results.json":"00fa4f1a5c91333e74f0b97293730abbdd8fc0aa719e55b2a64f0435d078d914"}


def ladders():
    keys=list(PINS)
    out={}
    for i,opcode,name,symbol in ((0,10,"build_op10_and4096_packet","W26B_JSON"),
                                   (2,12,"build_op12_and10000_packet","W28B_JSON")):
        text=b.pin(HERE.parent/keys[i],PINS[keys[i]])
        path=HERE.parent/keys[i+1]
        b.pin(path,PINS[path.name])
        fn,=[ast.get_source_segment(text,f) for f in ast.parse(text).body if isinstance(f,ast.FunctionDef)
             and f.name==name]
        namespace={"json":json,"struct":struct,symbol:path,
                   "combinations_with_replacement":itertools.combinations_with_replacement}
        exec(compile(fn,"<pinned tree constructor>","exec"),namespace)
        out[opcode]=namespace[name]()
    return out


IO=r"""
static volatile uint32_t *host_primary,*host_diag;
static uint8_t *host_bytes;
static uint32_t host_size,host_cap;
static void serial_putc(char ch) {
    if (host_size<host_cap) host_bytes[host_size]=(uint8_t)ch;
    ++host_size;
}
"""

ENTRY=r"""
int host_phase(volatile uint32_t *t,volatile uint32_t *d,const uint8_t *p,unsigned n,
               const uint8_t *binding,uint8_t *out,unsigned limit,const uint32_t *bus) {
    if (n<64 || rd_u32(p+20)!=n-64) return -1;
    uint32_t code=rd_u32(p+12);
    host_primary=t; host_diag=d;
    host_bytes=out; host_size=0; host_cap=limit;
    g_in_pipeline=bus!=0;
    if (bus) for (unsigned j=0;j<8;++j) g_bus_base[j]=bus[j];
    g_lcg=0x12345678U;
    switch (code) {
    @CALLS@
    default: return -1;
    }
    return host_size>host_cap ? -1 : (int)host_size;
}
"""


def source(method):
    text=b.legacy(method).split("static int dispatch_single_opcode(")[0]
    text=replace(text,section(text,"static inline void outb(","static void serial_puts("),IO)
    for addr,expr in (("TAPE_ADDR","host_primary"),("KILL_ADDR","host_diag")):
        original,=[s for s in text.splitlines() if s.startswith("#define "+addr+" ")]
        text=replace(text,original,"#define "+addr+" ((uintptr_t)"+expr+")")
    # Isolate the freestanding helpers from identically named host library functions.
    for token in ("memset","memcpy"):
        text=re.sub(r"\b"+token+r"\b","legacy_"+token,text)
        text=replace(text,"void *legacy_"+token+"(","static void *legacy_"+token+"(")
    require(all(v not in text for v in ("outb(","inb(","kmain(","serial_init(","0x04000000U","0x04100000U")),
            "Device service leaked")
    wrapper=b.source(method)
    admit=section(wrapper,"int v11_legacy_admit(","void v11_register_legacy_ops(")
    calls=[]
    for num in OPS:
        leaf,=re.findall(r"REG_OP\(\s*"+str(num)+r"U,.*?,\s*(run_op_\w+)\);",wrapper)
        calls.append(f"case {num}: {leaf}(t,d,p+64,n-64,binding,binding+32,p+24,n,binding+64); break;")
    text+="\n"+admit.replace("memcpy(","legacy_memcpy(")+ENTRY.replace("@CALLS@","\n".join(calls))
    if method in b.METHODS:
        text+="\nvoid poison(unsigned v) { legacy_memset(&v16_store,v,sizeof(v16_store)); }\n"
    return text


def compile_host(stack,method):
    unit=stack.enter_context(MathUnit(source(method)))
    fn=unit.function("host_phase",c.c_int,PTR,PTR,PTR,U32,PTR,PTR,U32,PTR)
    admit=unit.function("v11_legacy_admit",c.c_int,U32,c.c_char_p,U32)
    poison=unit.function("poison",None,U32) if method in b.METHODS else None
    return (fn,admit,poison),dict(source=unit.source_sha256,assembly=unit.assembly_sha256)


class Job:
    def __init__(self,pkt,bus=None,unseeded=False):
        code,=struct.unpack_from("<I",pkt,12)
        seed,=struct.unpack_from("<I",pkt,56)
        require(code in OPS and pkt[0:8]==b"HOLO140\0","Job domain")
        self.code,self.pkt=code,pkt
        if unseeded:
            primary,diag=(hashlib.shake_256(tag+pkt).digest(16384) for tag in (b"primary",b"diagnostic"))
        else:
            primary,diag=op.tapes(seed)
        self.base=None
        if bus is not None:
            self.base=(U32*8).from_buffer_copy(primary[16000:16032])
            primary=primary[:16000]+struct.pack("<8I",*(a^b for a,b in zip(self.base,bus,strict=True)))+primary[16032:]
        self.primary,self.diag=primary,diag
        self.bind=b"".join(hashlib.sha256(x).digest() for x in
                           (primary if bus is None else primary[:16000],pkt,b"abc"))
        self.left,self.right=b"\xd3"*32,b"\x79"*32
        self.data=(U8*(len(pkt)+64)).from_buffer_copy(self.left+pkt+self.right)
        self.t=(U8*16448)()
        self.d=(U8*16448)()
        self.out=(U8*16448)()
        self.args=(c.byref(self.t,32),c.byref(self.d,32),c.byref(self.data,32),len(pkt),self.bind,
                   c.byref(self.out,32),16384,self.base)

    def invoke(self,runner):
        fn,admit,_=runner
        require(admit(self.code,self.pkt[64:],len(self.pkt)-64)==1,"Admission "+str(self.code))
        for target,raw in ((self.t,self.primary),(self.d,self.diag),(self.out,bytes(16384))):
            c.memmove(target,self.left+raw+self.right,16448)
        begin=time.perf_counter_ns()
        n=fn(*self.args)
        duration=time.perf_counter_ns()-begin
        require(0<n<=16384 and bytes(self.data)==self.left+self.pkt+self.right,"Packet")
        primary,diag,out=map(bytes,(self.t,self.d,self.out))
        require(all(p.startswith(self.left) and p.endswith(self.right) for p in (primary,diag,out)),"Bounds")
        primary=primary[32:-32]
        if self.base is None:
            require(primary==self.primary,"Unrestored primary")
        else:
            require(primary[:16000]==self.primary[:16000] and primary[16032:]==self.primary[16032:],"Boundary")
            write={22:0xa0,24:0xa0,29:0xa0,35:0x60}.get(self.code,0)
            for j in range(8):
                sl=slice(16000+4*j,16004+4*j)
                require((write>>j)&1 or primary[sl]==self.primary[sl],"Forbidden bus write")
        wire=out[32:32+n]
        msg=json.loads(wire.splitlines()[1])
        require(wire==op.seal.frame(msg,self.base is not None) and msg["opcode"]==self.code and
                msg["sha_tape_before"]==msg["sha_tape_after"]==self.bind[:32].hex() and
                msg["tape_restored_exact"] is True and msg["initrd_sha256"]==digest(self.pkt) and
                msg["holo_json_sha256"]==self.pkt[24:56].hex() and msg["sha_abc"]==op.seal.ABC,"Receipt mismatch")
        return (wire,primary,diag[32:-32]),duration
