"""Induce a finite perturbation family and test timing rules on invented exercises.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import json
from pathlib import Path
from collections import Counter
from random import Random

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent/"generating_challengers"))
from induct53 import explain,remove,permute,check
from timing54 import choose

REPETITIONS = 4
SPAN = 4096
FUTURE = 128
AUDIT = 32


def identify(sequences):
    """Estimate how many changed cells and how many copies without assuming either."""
    work = Counter()
    rng = Random(5401734)
    certs = []
    histogram = [Counter() for _ in range(REPETITIONS+1)]
    for index,events in enumerate(sequences):
        exact = explain(events,work)
        if not exact:
            continue
        for i,counts in enumerate(histogram):
            data = permute(events,exact,rng,work) if i else events
            win = remove(data,exact,work)
            if win is None:
                continue
            (m,b,p,q),d,removed,gain = win
            work["filter"] += len(removed)+5
            if b!=1 or q!=p**m:
                continue
            k = len({t%(d*m) for t in removed})
            counts[m,k] += 1
            if not i:
                certs.append([index,d,p,m,k,gain])
    maximum = max(max(c.values(),default=0) for c in histogram[1:])
    size = Counter()
    for (m,k),n in histogram[0].items():
        if n>maximum:
            size[k] += n
    check(size)
    peak = max(size,key=size.get)
    support = [m for (m,k),n in histogram[0].items() if k==peak and n>maximum]
    def marginal(c):
        pooled = Counter()
        for (m,k),v in c.items():
            pooled[m] += v
        return pooled
    floor = max(max(marginal(c).values(),default=0) for c in histogram[1:])
    pool = sorted(m for m,n in marginal(histogram[0]).items() if n>floor)
    return dict(counts=[sorted(c.items()) for c in histogram],peak=peak,floor=maximum,
                joint=sorted(support),multiples=pool,pooled_floor=floor,certificates=certs,work=work)


def pack(ms):
    check(len(ms)==len(set(ms)) and all(2<=m<=11 for m in ms))
    return list(sum(1<<(m-2) for m in ms).to_bytes(2,"little"))


def decode(program):
    delay,share,peak,*groups = program
    check(0<=delay<=16 and peak==1 and 1<=share<=10 and len(groups)==4)
    def unpack(pair):
        value = int.from_bytes(bytes(pair),"little")
        ms = tuple(j+2 for j in range(10) if value&(1<<j))
        check(ms and pack(ms)==list(pair))
        return ms
    return delay*FUTURE,share,unpack(groups[:2]),unpack(groups[2:])


def induce(data,signs,visits):
    study = identify(data)
    check(study["peak"]==1 and 0<signs<visits)
    grid,pressure = choose(study["certificates"],study["multiples"],signs,visits,study["work"])
    program = [grid["ordinary"][0]//FUTURE,pressure[0],study["peak"],
               *pack(study["multiples"]),*pack(study["joint"])]
    return dict(study,grid=grid,pressure=pressure,program=program,policy=decode(program))


if __name__=="__main__":
    print(json.dumps(induce(*json.load(sys.stdin))))
