"""Use the checked single-bank OP63 callback with the existing S631 verifier.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: preserve the complete OP63 witness with no new static scratch bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_compact.py --demo large
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from contextlib import ExitStack
import json
import sys

import compact_checked as checked
from compact_checked import b,HERE,require
import run_scale as reader

EVIDENCE="15cc0b2cd8fc951c862ec2bc157a26764c130acc87f8a8dd48d9cf9f7829f537"


def pins():
    receipt=json.loads(b.pin(HERE/"check_compact.json",EVIDENCE))
    for entry in (receipt,json.loads((HERE/"compact_search.json").read_bytes()),
                  json.loads(b.pin(HERE/"check_scale_guest.json",reader.TEST_SHA))):
        for name,sha in entry["sources"].items():
            b.pin(HERE/name,sha)
    return receipt


def solve(pkt):
    reader.proof.problem(pkt)
    expected=pins()["alternating"]["images"]["main"]
    with ExitStack() as stack:
        unit=checked.Native(stack)
        require(unit.image==expected,"Compiler input or output changed. Revalidate the compact solver.")
        reply,_,ok=b.invoke(unit.entry,pkt)
        unit.guard.verify()
        require(ok,"Refused formula")
    return reader.envelope(pkt,reply)


def main():
    parser=argparse.ArgumentParser(description="Checked compact OP63 host solver for signed triples.")
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",choices=reader.DEMOS)
    source.add_argument("--dimacs",metavar="FILE",help="DIMACS file or - to read standard input")
    opt=parser.parse_args()
    try:
        if opt.demo:
            args=reader.example(opt.demo)
        else:
            n,rows=reader.dimacs(reader.read_file(opt.dimacs,reader.MAX_FORMULA))
            args=n,rows,reader.SEED
        sys.stdout.buffer.write(solve(b.packet(*args)))
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
