"""Run a checked S631 solution using the free suffix of the key array.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: permit a cross-array plan after checking the host solver and all sources
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_span24.py --demo displaced --explain
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from contextlib import ExitStack
import json
import sys

import span_bench as panel
from span_bench import v,b,d,tune,HERE,require
import run_duplex as parent
from run_duplex import reader

EVIDENCE="b87ee9597bb17e66bb352aa353afdc3f689c0aa6562bd44331d421dfa0fa2bcf"


def pins():
    parent.pins()
    tested=json.loads(b.pin(HERE/"check_span24.json",EVIDENCE))
    bench=json.loads(b.pin(HERE/"span_bench.json",tested["sources"]["span_bench.json"]))
    for record in (tested,bench):
        for name,sha in record["sources"].items():
            b.pin(HERE/name,sha)
    require(bench["images"]["span"]==tested["shared"]["image"],"Host control")
    return bench["images"]["span"]


def example(label):
    if label=="displaced":
        seed=panel.bench.SEED+9
        return 16641,tune.grouped(48,seed),seed
    return parent.example(label)


def solve(pkt,explain=False):
    reader.proof.problem(pkt)
    image=pins()
    with ExitStack() as stack:
        model=v.Native(stack)
        require(model.image==image,"Different compiler output. Revalidate this toolchain.")
        raw,_,allowed=b.invoke(model.entry,pkt)
        require(allowed,"Formula admission")
        result=reader.envelope(pkt,raw)
        reason,mag,cells,pc,ordinary,pairs,single=v.schedule(model)
        if explain:
            desc=dict(backend="native",decision=parent.REASONS[reason],pairs_in_support=cells,
                      bank_bytes=d.POOL,solver_bytes=image["bytes"])
            if reason==1:
                desc.update(instructions=pc,isolated_pairs=pairs,directed_terms=single,
                            command_bytes=(3 if mag else 4)*pc,sum_bytes=2*ordinary,common_magnitude=mag or None,
                            capacity_bytes=4399384+(4399384-4*cells if mag else 0))
            else:
                desc.update(cached_terms=pairs+single,rows_cached=ordinary)
            print(json.dumps(desc,separators=(",",":")),file=sys.stderr)
    return result


def main():
    parser=argparse.ArgumentParser(description="Checked native OP63 calculation and public certificate replay.")
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo",choices=(*reader.DEMOS,"groups","displaced"))
    src.add_argument("--dimacs",metavar="FILE",help="Signed triple clauses in DIMACS. Use - for stdin.")
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--explain",action="store_true",help="Report the selected format to stderr.")
    action.add_argument("--verify",metavar="ANSWER",help="Check a saved result without solving. Use - for stdin.")
    opt=parser.parse_args()
    try:
        require(not (opt.dimacs=="-" and opt.verify=="-"),"Only one input may use stdin")
        if opt.demo:
            args=example(opt.demo)
        else:
            n,clauses=reader.dimacs(reader.read_file(opt.dimacs,reader.MAX_FORMULA))
            args=n,clauses,reader.SEED
        pkt=b.packet(*args)
        if opt.verify is not None:
            result=reader.check(pkt,reader.read_file(opt.verify,reader.MAX_REPLY))
            print(json.dumps(dict(checked=True,**result),separators=(",",":")))
        else:
            sys.stdout.buffer.write(solve(pkt,opt.explain))
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as error:
        parser.error(str(error))


if __name__=="__main__":
    main()
