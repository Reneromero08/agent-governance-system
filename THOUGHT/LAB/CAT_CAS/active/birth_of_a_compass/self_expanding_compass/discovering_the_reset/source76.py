"""Keep the software tape, prior evidence and each protocol stage separate.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen,PIPE
from types import FunctionType
import sys
import json

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"finding_the_reference"
sys.path.insert(1,str(PARENT))
import source75 as prior
from source75 import require,pin

seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))
KEY = "e8d8e7a8a2bac56802e0f882f8402292e8bd82a65c54781722586d067c8bf06c"


def sources():
    require(pin(PARENT/"rule75.holo")==KEY,"prior")
    names = ("protocol.md","source76.py","world76.py","reader76.py","run76.py",
             "score76.py","tests76.py")
    return dict(parent=KEY,prior=prior.sources(),here={f:pin(HERE/f) for f in names})


@contextmanager
def receiver():
    with Popen([sys.executable,"-IB",str(HERE/"reader76.py")],text=True,
               stdin=PIPE,stdout=PIPE) as p:
        def send(op,*args):
            p.stdin.write(json.dumps([op,args],separators=(",",":"))+"\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline())
        try:
            yield send
        finally:
            p.stdin.close()
            require(p.wait()==0,"reader exit")


def pack(fits):
    # Base five. Zero ends a program, while port zero uses digit one.
    digits = []
    for pair in fits:
        for rec in pair:
            digits.extend(i+1 for i in rec["fit"] or [])
            digits.append(0)
    digits += [0]*(-len(digits)%3)
    return [a+5*b+25*c for a,b,c in zip(digits[::3],digits[1::3],digits[2::3])]


def unpack(values,n):
    seen = []
    word = []
    for x in values:
        assert 0<=x<125
        for i in range(3):
            j,x = x%5,x//5
            if j:
                word.append(j-1)
            else:
                seen.append(word or None)
                word = []
    assert len(seen)>=2*n and not word and not any(seen[2*n:])
    return [[seen[i],seen[i+1]] for i in range(0,2*n,2)]
