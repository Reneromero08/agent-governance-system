"""Use the guarded dense or compact solver with the selected pivot compiler.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: run the selected product on signed triples and independently verify each public answer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes and a shared bank of 36 basis rows
TAPE-NATIVE LOOP: apply the signed pair product, steer the dirty-tape solver, restore and verify all primary words
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_multiplicity.py --op 22 --demo fan
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

import argparse
from contextlib import ExitStack
import json
import struct
import sys

import run_basis as runner
from run_basis import reader
import check_multiplicity as tests
from check_multiplicity import b,g,z,digest,require,HERE,native,panel
from multiplicity_build import op

PIN="5b4e9c98567bc198e1079efd8424dff75fce76831956a6b80fcdb3042b17e471"
LAYOUTS={"dense":"compiled","bitmap":g.FAST,"prefix":g.SMALL,"control":"dense"}


def pins():
    record=json.loads(z.build.pin(HERE/"check_multiplicity.json",PIN))
    for name,sha in record["sources"].items():
        z.build.pin(HERE/name,sha)
    require(panel.choice()==record["route"],"Wrong route")
    runner.pins()
    return record


def dimacs(data,code):
    if code in z.CODES:
        return runner.dimacs(data,code)
    n,rows=reader.dimacs(data)
    m=len(rows)
    require(code in (11,14) and n<=520 and m<=3200,"Expected 3..520 variables and up to 3200 triples")
    controls=(12,0) if code==11 else (16,8)
    payload=struct.pack("<6I",n,m,16,16,*controls)+rows.tobytes()
    return native.Job(op.packet(code,payload,runner.SEED,"multi_dimacs"))


def fan(code):
    # Two triples with a common pivot. Expose all operators on the
    # same family, with the original OP11 and OP22 problem sizes.
    require(code in native.K2,"Operation")
    m=3200 if code==11 else 1800
    data=f"p cnf 5 {m}\n".encode()+b"1 2 3 0\n1 4 5 0\n"*(m//2)
    return dimacs(data,code)


def envelope(job,msg):
    if job.code in z.CODES:
        return runner.envelope(job,msg)
    require(job.code in (11,14) and job.base is None and type(msg) is dict and "error" not in msg,"Reply")
    for k,v in (("initrd_sha256",digest(job.pkt)),("initrd_bytes",len(job.pkt)),
                ("sha_tape_before",digest(job.primary)),("sha_tape_after",digest(job.primary)),
                ("tape_restored_exact",True),("mb_magic_ok",True),("sha_abc",op.seal.ABC),
                ("tape_bytes",16384),("holo_json_sha256",job.pkt[24:56].hex()),("opcode",job.code),
                ("n_vars",struct.unpack_from("<I",job.pkt,64)[0]),("m_clauses",struct.unpack_from("<I",job.pkt,68)[0])):
        require(type(msg[k]) is type(v) and msg[k]==v,"Bad binding "+k)
    require(type(msg["witness"]) is str and type(msg["after_bethe_unsat"]) is int and
            0<=msg["after_bethe_unsat"]<=msg["m_clauses"],"Bad assignment or intermediate")
    g.check(job.code,job.pkt[64:],op.seal.frame(msg),False)
    u=msg["final_unsat"]
    result=dict(status="SAT" if not u else "UNKNOWN",violations=u,refinement="ran",witness=msg["witness"],
                packet_sha256=digest(job.pkt))
    return json.dumps(dict(format="basis-host-v1",result=result,receipt=msg),allow_nan=False,
                      separators=(",",":")).encode("ascii")+b"\n"


def check(job,data):
    require(0<len(data)<=reader.MAX_REPLY,"Answer size")
    obj=json.loads(data)
    require(type(obj) is dict and envelope(job,obj["receipt"])==data,"Inconsistent answer")
    return obj["result"]


def solve(job,layout):
    record=pins()
    k=LAYOUTS[layout]
    with ExitStack() as stack:
        engine=b.Candidate(stack,*tests.method(k,record["route"]))
        require(engine.info==record["images"][k],"Revalidate compiler input and output")
        (wire,_,_),_=engine.invoke(job)
    return envelope(job,json.loads(wire.splitlines()[1]))


def main():
    parser=argparse.ArgumentParser(description="Native signed-triple solver with grouped pivot products")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo",choices=("cutoff","fan"))
    mode.add_argument("--dimacs",metavar="FILE",help="DIMACS file or - for stdin")
    parser.add_argument("--op",type=int,choices=native.K2,default=22)
    parser.add_argument("--layout",choices=LAYOUTS,default="dense",help="control disables grouping")
    parser.add_argument("--verify",metavar="ANSWER",help="Check a saved answer without compiling")
    args=parser.parse_args()
    try:
        require(__debug__,"Use Python without -O")
        require(not (args.verify==args.dimacs=="-"),"Only one stream can use stdin")
        if args.demo=="fan":
            job=fan(args.op)
        elif args.demo=="cutoff":
            require(args.op in z.CODES,"Cutoff demo requires OP22, OP24, OP29 or OP40")
            job=runner.demo(args.op)
        else:
            job=dimacs(reader.read_file(args.dimacs,reader.MAX_FORMULA),args.op)
        if args.verify:
            print(json.dumps(check(job,reader.read_file(args.verify,reader.MAX_REPLY)),sort_keys=True))
        else:
            sys.stdout.buffer.write(solve(job,args.layout))
    except (ValueError,OSError,TypeError,KeyError,OverflowError,RecursionError,struct.error) as exc:
        parser.error(str(exc))


if __name__=="__main__":
    main()
