"""Bind the parent, sealed programs and costs to the borrowed Lab tape.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_question_agreement"
sys.path.insert(1,str(PARENT))
import source59 as base
from source59 import require,pin,checksum,inspect,WINDOW,HORIZON
from run59 import files as previous,READER as OLD

seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {f:pin(HERE/f) for f in names}
