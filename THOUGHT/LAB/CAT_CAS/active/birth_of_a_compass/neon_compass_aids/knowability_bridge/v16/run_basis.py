"""Run or independently recount a signed-triple witness with OP22, 24, 29 or 40.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: return a checked assignment and an exact score even when all refinements are pruned
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed-point workspace study with public solver readouts
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: use the reconstructed vector for steering, uncompute and verify each primary word
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_basis.py --demo cutoff
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
from contextlib import ExitStack
import json
import struct
import sys

import check_basis as test
from check_basis import z,g,require,digest,HERE,native,op
import run_scale as reader

PIN="3b4ba59b02639dddd5dda3e6e0170d4e9f28d261cb1826a19402e116f6385f58"
SEED=151


def pins():
    receipt=json.loads(z.build.pin(HERE/"check_basis.json",PIN))
    for name,sha in receipt["sources"].items():
        z.build.pin(HERE/name,sha)
    return receipt["images"]


def dimacs(data,code):
    n,rows=reader.dimacs(data)
    m=len(rows)
    require(code in z.CODES and n<=520 and m<=3200,"Expected 3..520 variables and up to 3200 signed triples")
    ctl={22:SEED,24:0,29:0,40:145}[code]
    cap=b"HOLOCP10"+bytes(216) if code==40 else b""
    body=struct.pack("<6I",n,m,16,16,2,ctl)+cap+rows.tobytes()
    return native.Job(op.packet(code,body,SEED,"basis_dimacs"))


def validate(job,msg):
    require(type(msg) is dict and job.base is None,"Standalone answer required")
    wire=op.seal.frame(msg)
    for name,expected in (("initrd_sha256",digest(job.pkt)),("initrd_bytes",len(job.pkt)),
                          ("sha_tape_before",digest(job.primary)),("sha_tape_after",digest(job.primary)),
                          ("tape_restored_exact",True),("mb_magic_ok",True),("sha_abc",op.seal.ABC),
                          ("tape_bytes",16384),("holo_json_sha256",job.pkt[24:56].hex()),("opcode",job.code)):
        require(type(msg[name]) is type(expected) and msg[name]==expected,"Binding failed for "+name)
    require("error" not in msg and not msg.get("tamper_rejected") and type(msg["witness"]) is str,"Refusal")
    for key in ("n_vars","m_clauses","cycles_used","eff_cycles"):
        if key in msg:
            require(type(msg[key]) is int,"Non-integer "+key)
    body=job.pkt[64:]
    cycles,mode=struct.unpack_from("<2I",body,16)
    g.check(job.code,body,wire,False)
    u=msg["final_unsat"]
    if job.code==40:
        # The standalone CLI accepts only the canonical unsealed genesis.
        genesis=body[24:248]
        require(genesis==b"HOLOCP10"+bytes(216) and msg["parent_seal_verified"] is True
                and msg["in_generation"]==0 and msg["out_generation"]==1 and msg["p0_milli"]==mode,
                "Bad parent")
        cap=bytearray(genesis[:192])
        struct.pack_into("<II",cap,8,1,1+4*(u==0))
        cap[16:48]=bytes.fromhex(digest(genesis[:192]))
        cap[48:80]=job.bind[:32]
        struct.pack_into("<H",cap,134,mode)
        struct.pack_into("<I",cap,156,u)
        cap[160:192]=bytes.fromhex(digest(msg["witness"].encode()))
        require(cap.hex()+digest(cap)==msg["minted_capsule_hex"] and
                cap[16:48].hex()==msg["parent_seal_sha256"],"Capsule mismatch")
    else:
        if job.code in (24,29):
            field="use_sky_softsign" if job.code==29 else "use_softsign_ylan"
            require(msg[field] is (mode!=1) and msg["bus_live"] is False,"Wrong path")
            cycles=cycles if mode!=1 else 1
            require(msg["eff_cycles"]==cycles,"Effective cycles")
        require(msg["cycles_used"]==(msg["solved_cyc"]+1 if u==0 else cycles),"Incomplete restart")
    if not u:
        require(msg["solved_cyc"]<cycles,"Invalid cycle")
    return dict(status="SAT" if u==0 else "UNKNOWN",violations=u,refinement="skipped" if
                msg.get("raw_fallback") else "ran",witness=msg["witness"],packet_sha256=digest(job.pkt))


def envelope(job,msg):
    record=dict(format="basis-host-v1",result=validate(job,msg),receipt=msg)
    return json.dumps(record,allow_nan=False,separators=(",",":")).encode("ascii")+b"\n"


def check(job,data):
    require(0<len(data)<=reader.MAX_REPLY,"Answer size")
    obj=json.loads(data)
    require(type(obj) is dict and envelope(job,obj["receipt"])==data,"Inconsistent answer")
    return obj["result"]


def solve(job,method):
    expected=pins()[method]
    with ExitStack() as stack:
        engine=z.Candidate(stack,method,change=g.harden)
        require(engine.info==expected,"Revalidate compiler or source")
        (wire,_,_),_=engine.invoke(job)
    return envelope(job,json.loads(wire.splitlines()[1]))


def demo(code):
    i={22:0,24:1,29:2,40:4}[code]
    return test.cube(i)[0]


def main():
    parser=argparse.ArgumentParser(description="Guarded native basis solver for signed triples")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",choices=["cutoff"])
    group.add_argument("--dimacs",metavar="FILE",help="Signed triples in DIMACS format or - for stdin")
    parser.add_argument("--op",type=int,choices=z.CODES,default=22)
    parser.add_argument("--small",action="store_true",help="Use the smaller prefix representation")
    parser.add_argument("--verify",metavar="ANSWER",help="Check a saved assignment and residual without compilation")
    args=parser.parse_args()
    try:
        require(__debug__,"Use Python without -O")
        require(not (args.dimacs==args.verify=="-"),"Only one input may use stdin")
        job=demo(args.op) if args.demo else dimacs(reader.read_file(args.dimacs,reader.MAX_FORMULA),args.op)
        if args.verify:
            print(json.dumps(check(job,reader.read_file(args.verify,reader.MAX_REPLY)),sort_keys=True))
        else:
            sys.stdout.buffer.write(solve(job,g.SMALL if args.small else g.FAST))
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError,struct.error) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
