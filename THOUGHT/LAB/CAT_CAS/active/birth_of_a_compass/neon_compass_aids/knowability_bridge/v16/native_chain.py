"""Execute continuous native R601 chains with and without a per-step observer.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify volatile work, transcript and exact restoration across a million steps
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 routable words and a protected suffix on a 4096-word tape
TAPE-NATIVE LOOP: borrow, compute, undo and verify, including on partial failure
REPRO: nice -n 15 ionice -c 3 python3 -B v16/native_chain.py
HARDWARE DEPENDENCY: x86-64 Linux host only
"""

import ctypes as c
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import time

from native_math import MathUnit, HERE, PTR, U32, U8, FLAGS, LIBRARY, digest
import reversible as rev
from reversible import require
from seal_build import CONTROL, pin, replace
import verify_chain as vc


def compressor():
    name="holo_qemu_unified_4pillar_vm_v10.c"
    text=pin(HERE.parent/name,CONTROL["full_source_sha256"][name])
    return "#include <stdint.h>\n"+text[text.index("static const uint32_t SHA256_K"):
                                       text.index("static void sha256_bytes")]


def core(fault=None):
    record=json.loads((HERE/"chain_callbacks.json").read_bytes())
    for name,sha in record["sources"].items():
        pin(HERE/name,sha)
    body=vc.unit(fault).split("_Static_assert",1)[0]
    return compressor()+body


def observed(code):
    """Instrument the loop itself with an unspecialized clean interpreter."""
    marker="        if (r.i>=4000U"
    code=replace(code,marker,"""        if (r.i>=4000U || r.j>=4000U || r.i==r.j || r.program>=16U) return 0;
        uint32_t a=tape[r.i], b=tape[r.j], cx=value.x, cy=value.y;
        for (unsigned f=0; f<n; ++f) {
            const uint8_t *c=p+24+4*(n*r.program+f);
            uint32_t w=(uint32_t)c[3]*16777216U+c[2]*65536U+c[1]*256U+c[0];
            if (f%2) cy+=w*cx; else cx+=w*cy;
        }
"""+marker)
    marker="        r60_absorb(&trace,s);"
    return replace(code,marker,"""        if (tape[r.i]!=a || tape[r.j]!=b || value.x!=cx || value.y!=cy) return 0;
"""+marker)


def entry(code):
    return code+"""
_Static_assert(sizeof(R60End)==48,"Unexpected result size");
int run_host(volatile uint32_t *t, const uint8_t *data, uint32_t size, R60End *out) {
    return r60_run(t,data,size,out);
}
"""


def function(unit):
    return unit.function("run_host",c.c_int,c.POINTER(U32),c.c_char_p,U32,PTR)


def timer(fn,data,before,reference):
    require(len(before)==16384,"Tape size")
    # The two exterior words are sentinels outside the tape, never passed as cells.
    original=b"\x97"*4+before+b"\x51"*4
    buf=(U32*4098).from_buffer_copy(original)
    tape=c.cast(c.byref(buf,4),c.POINTER(U32))
    out=(U32*12).from_buffer_copy(b"\xd2"*48)
    t=time.perf_counter_ns()
    accepted=fn(tape,data,len(data),out)
    elapsed=time.perf_counter_ns()-t
    require(bytes(buf)==original,"Tape or boundary mismatch")
    if reference is None:
        require(accepted==0 and bytes(out)==b"\xd2"*48,"Published partial answer")
    else:
        target=struct.pack("<4I",*[reference[k] for k in ("state","steps","x","y")])
        require(accepted==1 and bytes(out)==target+bytes.fromhex(reference["trace_sha256"]),
                "Final state or ordered trace mismatch")
    return elapsed


def arbitrary(tag):
    return hashlib.shake_256(b"native/occupied/"+tag.encode()).digest(16384)


def faults():
    sites=("    *u=*u+x;","    *v=*v+y;","    *u=*u-x;","    *v=*v-y;")
    # Both first-stage operands are nonzero. Omitting one write must fail.
    data=rev.payload(9,32,17)
    require(all(struct.unpack_from("<II",data,16)),"Unobservable fault")
    codes={k:core(k) for k in vc.VARIANTS[1:]}
    for i,site in enumerate(sites):
        codes["omit"+str(i)]=replace(core(),site,"")
    marker="        R60Route r=r60_route(s);"
    codes["last"]=replace(core(),marker,marker+"\n        if (k+1U==count) maps[r.program].a=maps[r.program].b=0;")
    report={}
    for tag,code in codes.items():
        with MathUnit(entry(code)) as unit:
            args=rev.payload(9,32,1_000_000) if tag=="last" else data
            timer(function(unit),args,arbitrary(tag),None)
            report[tag]=dict(steps=vc.read(args)[0],assembly=unit.assembly_sha256)
    return report


def main():
    start=time.perf_counter_ns()
    with MathUnit(entry(core())) as normal, MathUnit(entry(observed(core()))) as audit:
        builds=time.perf_counter_ns()-start
        plain,measured=function(normal),function(audit)
        cases=0
        for name,data,valid in vc.cases():
            ref=vc.reference(data) if valid else None
            for fn in (plain,measured):
                timer(fn,data,arbitrary(name),ref)
            cases+=1
        model=json.loads((HERE/"reversible_receipt.json").read_bytes())["result"]
        jobs={}
        for name,seed,n in (("known",model["seed"],32),("fresh",0xa7337819,127)):
            data=rev.payload(seed,n,1_000_000)
            tape=(struct.pack("<4096I",*rev.tape_words(seed)) if name=="known" else arbitrary(name))
            begin=time.perf_counter_ns()
            expected=vc.reference(data)
            middle=time.perf_counter_ns()
            require(vc.reference(data,basis=True)==expected,"Host oracles disagree")
            end=time.perf_counter_ns()
            if name=="known":
                require(expected["trace_sha256"]==model["stage_trace_sha256"] and
                        digest(tape)==model["before"] and digest(data)==model["workload_sha256"],
                        "Known case drift")
            extra=timer(measured,data,tape,expected)
            elapsed=[timer(plain,data,tape,expected) for _ in range(5)]
            jobs[name]=dict(seed=seed,n=n,input_sha256=digest(data),tape_sha256=digest(tape),
                            result=expected,interpreter_ns=middle-begin,basis_ns=end-middle,
                            observed_ns=extra,normal_ns=elapsed,median_ns=statistics.median(elapsed))
        images={name:dict(source=u.source_sha256,assembly=u.assembly_sha256)
                for name,u in (("original",normal),("instrumented",audit))}
    record=dict(scope="In-process x86-64 arithmetic only, no guest or UART",
                flags=FLAGS,library=LIBRARY,compiler=subprocess.check_output(
                    ["gcc","--version"],text=True).splitlines()[0],
                cases_per_build=cases,build_ns=builds,images=images,jobs=jobs,refusals=faults(),
                sources={p.name:digest(p.read_bytes()) for p in (Path(__file__),HERE/"native_math.py",
                         HERE/"chain_callbacks.json",HERE/"reversible_receipt.json",
                         HERE/"seal_stream.h",HERE/"verify_chain.py",HERE/"reversible.py")})
    print(json.dumps(record,indent=2,sort_keys=True))


if __name__=="__main__":
    main()
