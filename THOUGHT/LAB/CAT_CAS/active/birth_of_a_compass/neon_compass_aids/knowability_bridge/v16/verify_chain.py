"""Independent clean evaluation and strict application receipts for the R601 build.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify each recovered pair, trace and final state, including the refusal path
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4000 work words, 16 reversible maps, two numerical lanes
TAPE-NATIVE LOOP: check the transcript of restored translations against a clean forward replay
REPRO: python3 -B v16/check_chain.py
HARDWARE DEPENDENCY: none
"""

import hashlib
import json
import struct
from reversible import MASK, TRACE, interpret, payload, require, tape_words


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(blob):
    require(len(blob)>=24, "R601 header")
    magic,steps,n,s,x,y = struct.unpack_from("<4s5I",blob)
    require(magic==b"R601" and 1<=steps<=1_000_000 and 1<=n<=128 and s and (x|y)&1 and
            len(blob)==24+64*n, "R601 domain")
    return steps,s,x,y,list(struct.iter_unpack(f"<{n}I",blob[24:]))


def reference(blob, *, basis=False):
    """Either interpret all instructions or interpret two columns per program once."""
    steps,s,x,y,programs = read(blob)
    if basis:
        maps = []
        for p in programs:
            a,c = interpret(p,1,0)
            b,d = interpret(p,0,1)
            require((a*d-b*c)&MASK==1, "Invalid linear map")
            maps.append((a,b,c,d))
    trace = hashlib.sha256()
    for _ in range(steps):
        s = (s^(s*8192))&MASK
        s ^= s//131072
        s = (s^(s*32))&MASK
        if basis:
            a,b,c,d = maps[s>>28]
            x,y = (a*x+b*y)&MASK,(c*x+d*y)&MASK
        else:
            x,y = interpret(programs[s>>28],x,y)
        trace.update(TRACE.pack(s,x,y))
    return dict(steps=steps,state=s,x=x,y=y,trace_sha256=trace.hexdigest())


def expected(packet, result, *, routed=False):
    magic,version,op,flags,size,holo,seed,reserved = struct.unpack_from("<8sIIII32sII",packet)
    require(magic==b"HOLO140\0" and version==flags==1 and not reserved and
            size==len(packet)-64 and (op in (18,44) if routed else op==60),"Outer packet")
    cells = 4000 if routed else 4096
    tape = sha(struct.pack(f"<{cells}I",*tape_words(seed)[:cells]))
    fields = dict(opcode=60,op_name="R601",mb_magic_ok=True,sha_abc=sha(b"abc"),
                  initrd_bytes=len(packet),initrd_sha256=sha(packet),holo_json_sha256=holo.hex(),
                  tape_bytes=4*cells,sha_tape_before=tape,sha_tape_after=tape,
                  tape_restored_exact=True,accepted=result is not None)
    if result is None:
        fields["error"]="r601_refused"
    else:
        fields.update(result)
    return fields


def check(msg, exact):
    # Include types and the exact field set. Python alone equates true and 1.
    require(json.dumps(msg,sort_keys=True,allow_nan=False)==json.dumps(exact,sort_keys=True,
            allow_nan=False),"R601 receipt mismatch")


def mutations(msg):
    count = 0
    for key,value in msg.items():
        changed = {bool:lambda v:int(v), int:lambda v:v^1, str:lambda v:"!"+v[1:]}[type(value)](value)
        for edit in ({**msg,key:changed},{k:v for k,v in msg.items() if k!=key}):
            try:
                check(edit,msg)
            except ValueError:
                count+=1
            else:
                raise AssertionError("Accepted mutation "+key)
    return count


def cases():
    for i,(seed,n,steps) in enumerate(((0,1,1),(1,2,4),(2,7,5),(0xffffffff,128,16),
                                      (0xa511e9b3,31,101),(0x6b334eaa,64,1023))):
        yield f"good{i}",payload(seed,n,steps),True
    good = payload(0x441be,3,11)
    bad = [b"",good[:23],good[:-1],good+b"\0",b"S"+good[1:]]
    for offset,value in ((4,0),(4,1_000_001),(8,0),(8,129),(8,0xffffffff),(12,0),(16,2)):
        b = bytearray(good)
        struct.pack_into("<I",b,offset,value)
        if offset==16:
            struct.pack_into("<I",b,20,4)
        bad.append(bytes(b))
    for i,blob in enumerate(bad):
        yield f"bad{i}",blob,False


def unit(fault=None):
    """Opt-in C source with two omission controls and a late refusal."""
    from reversible import HERE
    header = (HERE/"reversible.h").read_text()
    chain = (HERE/"reversible_chain.h").read_text()
    if fault in ("no_undo","no_translation"):
        sites = ["    *u=*u-x;\n    *v=*v-y;"]
        if fault=="no_translation":
            sites.append("    *u=*u+x;\n    *v=*v+y;")
        for site in sites:
            require(header.count(site)==1, "Lost omission control")
            header=header.replace(site,"")
    elif fault=="late":
        marker = "        R60Route r=r60_route(s);"
        require(chain.count(marker)==1, "Lost late refusal")
        chain=chain.replace(marker,marker+"\n        if (k==7U) maps[r.program].a=maps[r.program].b=0;")
    else:
        require(fault is None,"Unknown fault")
    return header+"\n"+chain+"\n"+(HERE/"reversible_guest.c").read_text().replace(
        '#include "serial_guest.c"',"")


def source(fault=None):
    return '#include "serial_guest.c"\n'+unit(fault)


VARIANTS = (None,"no_undo","no_translation","late")
