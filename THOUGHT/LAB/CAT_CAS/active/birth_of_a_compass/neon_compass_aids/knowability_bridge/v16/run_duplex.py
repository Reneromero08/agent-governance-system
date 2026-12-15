"""Solve signed triples with the selected OP63 compiler and verify S631 answers.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: compile isolated symmetric pairs and preserve exact OP63 numerical results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: opt-in standalone solver
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, one serialized phase bank and charged high tails
TAPE-NATIVE LOOP: compare each reversible sum, verify closure and certify the witness
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/run_duplex.py --demo groups --explain
HARDWARE DEPENDENCY: GCC and libLLVM 21.1 on x86-64
"""

import argparse
from contextlib import ExitStack
import json
import sys

import uniform_bench as bench
from uniform_bench import study,tune,u,d,b,require,HERE
import run_compact as previous
from run_compact import reader

EVIDENCE="cedd5ee9f6de2a073402f4f0df650d0bf776f4b1513894b4bb59b544a4111947"
REASONS=("original program fits","paired program","row too wide","degree beyond packed range",
         "temporary row exceeds bank","program and outputs exceed bank")


def pins():
    previous.pins()
    hashes={"uniform_bench.json":EVIDENCE}
    for name in ("uniform_bench.json","uniform_search.json","check_duplex.json","duplex_search.json"):
        entry=json.loads(b.pin(HERE/name,hashes[name]))
        for file,sha in entry["sources"].items():
            require(hashes.setdefault(file,sha)==sha,"Conflicting source "+file)
            b.pin(HERE/file,sha)
    return bench.choice()


def example(label):
    if label=="groups":
        seed=bench.SEED+7
        return 16641,tune.grouped(8,seed),seed
    return reader.example(label)


def solve(pkt,explain=False):
    reader.proof.problem(pkt)
    mode,image=pins()
    with ExitStack() as stack:
        model=u.Native(stack,eager=mode)
        require(model.image==image,"Different compiler output. Revalidate this toolchain.")
        raw,_,allowed=b.invoke(model.entry,pkt)
        require(allowed,"Formula admission")
        result=reader.envelope(pkt,raw)
        reason,mag,cells,pc,ordinary,pairs,single=study.schedule(model)
        if explain:
            desc=dict(backend="native",decision=REASONS[reason],pairs_in_support=cells,
                      bank_bytes=d.POOL,solver_bytes=image["bytes"])
            if reason==1:
                desc.update(instructions=pc,isolated_pairs=pairs,directed_terms=single,ordinary_outputs=ordinary,
                            command_bytes=(3 if mag else 4)*pc,sum_bytes=2*ordinary,common_magnitude=mag or None)
            else:
                desc.update(cached_terms=pairs+single,rows_cached=ordinary)
            print(json.dumps(desc,separators=(",",":")),file=sys.stderr)
    return result


def main():
    parser=argparse.ArgumentParser(description="Checked native OP63 calculation and public certificate replay.")
    src=parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--demo",choices=(*reader.DEMOS,"groups"))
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
