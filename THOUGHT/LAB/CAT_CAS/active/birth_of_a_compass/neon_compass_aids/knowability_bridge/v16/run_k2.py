"""Pick an exact signed-triple format before dispatching to a pinned native solver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: choose between S631 and S641 without truncating an input or retrying a failed computation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded-degree signed triples and explicit proof verification
CARRIER: catalytic_tape
GEOMETRY: 4096 words per physical tape, both clean high tails, one shared phase bank
TAPE-NATIVE LOOP: add the directed terms through occupied words, extract, undo and verify
REPRO: repository Python -B -W error v16/run_k2.py --demo limit --explain
HARDWARE DEPENDENCY: Linux x86-64 GCC and libLLVM 21.1 for host arithmetic
"""

import argparse
from contextlib import ExitStack,contextmanager
import ctypes as c
import json
import sys
from threading import Lock

import run_span24 as span
import run_wide as wide
from run_wide import w,proof,require,digest,HERE,study,read_file
from power_pairs import np

FRONTIER="8c2e73cbd911e5bbbe1500ea34e707f41e5ac1ed18920519f19cd612ec0f8b50"
SMALL=span.d.POOL
LARGE=52548800
DEMOS=(*span.reader.DEMOS,"groups","displaced",*wide.DEMOS)


def example(name):
    if name in wide.DEMOS:
        return study.formula(wide.DEMOS.index(name))
    n,rows,seed=span.example(name)
    return n,rows.astype("<i4"),seed


def prepare(n,rows,seed,*,force_wide=False):
    require(type(n) is int and 3<=n<=w.N and type(seed) is int and 0<=seed<2**32,"Dimensions or seed")
    require(type(rows) is np.ndarray and rows.dtype==np.dtype("<i4") and rows.ndim==2 and
            rows.shape[1]==3 and len(rows)<=w.M,"Expected a signed int32 triple array")
    # A narrowing cast can turn 65537 into a valid variable 1. Validate the
    # original values first, using a private snapshot for the cast and packet.
    if not force_wide and n<=32767 and len(rows)<=33282:
        source=rows.copy(order="C")
        idx=np.sort(np.abs(source.astype(np.int64)),axis=1)
        require(np.all(idx>0) and np.all(idx<=n) and np.all(idx[:,1:]>idx[:,:-1]),"Bad variable")
        degrees=np.bincount(idx.ravel(),minlength=n+1)
        if degrees.max()<=255 and int(np.sum(3*degrees*(degrees-1)))<=1500000:
            pkt=w.b.packet(n,source.astype("<i2"),seed)
            span.reader.proof.problem(pkt)
            return 63,pkt
        rows=source
    pkt=w.packet(n,rows,seed)
    proof.problem(pkt)
    return 64,pkt


def check(n,rows,seed,data):
    code,pkt=prepare(n,rows,seed)
    reader=span.reader if code==63 else wide
    return code,reader.check(pkt,data)


def pinned():
    ledger=json.loads(w.b.pin(HERE/"wide_frontier.json",FRONTIER))
    for name,sha in ledger["sources"].items():
        w.b.pin(HERE/name,sha)
    tests=study.read("check_wide")
    w.b.pin(HERE/"run_span24.py",tests["sources"]["run_span24.py"])
    mode,image=wide.pins()
    require(image["sizes"][0]==LARGE and SMALL<LARGE,"Storage")
    return mode,{63:span.pins(),64:image}


@contextmanager
def session(codes=(63,64)):
    """Yield a serial solve function. A single-use session can request just one build."""
    wanted=frozenset(codes)
    require(__debug__ and wanted and wanted<={63,64},"Bad solver set")
    mode,images=pinned()
    pool=w.p.Guard(LARGE if 64 in wanted else SMALL)
    lock=Lock()
    active=True
    with ExitStack() as stack:
        engines={}
        if 63 in wanted:
            engines[63]=span.v.Native(stack,addr=pool.addr)
        if 64 in wanted:
            engines[64]=w.Native(stack,mode,addr=pool.addr)
        require(all(units.image==images[k] for k,units in engines.items()),"Different compiler output")

        def solve(n,rows,seed,*,force_wide=False):
            with lock:
                require(active,"Closed solver session")
                code,pkt=prepare(n,rows,seed,force_wide=force_wide)
                require(code in engines,"Requested backend is unavailable")
                engine=engines[code]
                if code==63:
                    edge=c.string_at(pool.addr+SMALL,32)
                    raw,ns,ok=w.b.invoke(engine.entry,pkt)
                    require(c.string_at(pool.addr+SMALL,32)==edge,"Narrow bank boundary")
                    envelope=span.reader.envelope(pkt,raw)
                    plan=span.v.schedule(engine)
                else:
                    raw,ns,ok,turns=engine.invoke(pkt)
                    envelope=wide.answer(pkt,raw)
                    plan=dict(passes=24-sum(t[0] for t in turns),stream=max(t[1] for t in turns))
                pool.verify()
                require(ok,"Admission")
                return envelope,dict(opcode=code,bank_bytes=pool.size,packet_bytes=len(pkt),
                                     callback_ns=ns,plan=plan)

        try:
            yield solve
        finally:
            with lock:
                active=False
                pool.verify()


def main():
    parser=argparse.ArgumentParser(description="Select and verify an S631 or S641 numerical solution.")
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--demo",choices=DEMOS)
    group.add_argument("--dimacs",help="DIMACS signed triples or - for stdin")
    action=parser.add_mutually_exclusive_group()
    action.add_argument("--verify",metavar="ANSWER",help="Verify an answer without solving. Use - for stdin")
    action.add_argument("--explain",action="store_true")
    opt=parser.parse_args()
    try:
        require(__debug__ and not (opt.dimacs=="-" and opt.verify=="-"),"Use checks and at most one stdin")
        formula=example(opt.demo) if opt.demo else wide.dimacs(read_file(opt.dimacs,wide.MAX_SOURCE))
        if opt.verify is not None:
            code,result=check(*formula,read_file(opt.verify,wide.MAX_ANSWER))
            print(json.dumps(dict(checked=True,opcode=code,**result),separators=(",",":")))
        else:
            code=prepare(*formula)[0]
            with session([code]) as solve:
                answer,info=solve(*formula)
            if opt.explain:
                print(json.dumps(info,separators=(",",":")),file=sys.stderr)
            sys.stdout.buffer.write(answer)
    except (OSError,ValueError,KeyError,TypeError,RecursionError,OverflowError) as err:
        parser.error(str(err))


if __name__=="__main__":
    main()
