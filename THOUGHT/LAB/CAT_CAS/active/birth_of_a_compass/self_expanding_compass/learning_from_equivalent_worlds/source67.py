"""Reuse the installed tape format and inherited solver without editing either.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_which_change_to_make"
sys.path.insert(1,str(PARENT))
import source66 as parent
from source66 import require,pin,digest
from run66 import READER as OLD

seal = FunctionType(parent.seal.__code__,dict(parent.seal.__globals__,HERE=HERE))
fetch = FunctionType(parent.fetch.__code__,dict(parent.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {name:pin(HERE/name) for name in names}
