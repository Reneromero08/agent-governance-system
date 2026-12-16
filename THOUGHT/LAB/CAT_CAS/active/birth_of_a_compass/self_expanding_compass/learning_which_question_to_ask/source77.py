"""Isolated proposal protocol and reversible Reader 76 lineage.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B run77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
from contextlib import contextmanager
from pathlib import Path
from subprocess import Popen,PIPE
from types import FunctionType
from hashlib import sha256
import sys
import json
# Preload the inherited register dependency before traversing the deep
# chain of readers. Importing it at the oldest frame exceeds Python's
# default recursion limit before any model is loaded.
import torch
torch.use_deterministic_algorithms(True)  # Triggers the lazy Inductor import in pointer.py.

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"discovering_the_reset"
sys.path.insert(1,str(PARENT))
import source76 as prior
from source76 import require,pin

KEY = "acff9280d568820974cbf5f38865267da6a93e33e77f41af8cd436678a3baca4"
seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))


def digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def sources():
    names = ("protocol.md","source77.py","ask77.py","banks77.py","grade77.py","run77.py","tests77.py")
    require(pin(PARENT/"models76.holo")==KEY,"wrong model deck")
    return dict(parent=KEY,prior=prior.sources(),here={f:pin(HERE/f) for f in names})


@contextmanager
def receiver():
    with Popen([sys.executable,"-IB",str(HERE/"ask77.py")],text=True,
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
