"""Anchor the experiment to Reader 63 without editing its carriers or protocols.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_choose_instruments"
sys.path.insert(1,str(PARENT))
import source63 as parent
from source63 import require,pin
from control63 import READER as OLD,digest

seal = FunctionType(parent.seal.__code__,dict(parent.seal.__globals__,HERE=HERE))
fetch = FunctionType(parent.fetch.__code__,dict(parent.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {f:pin(HERE/f) for f in names}
