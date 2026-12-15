"""Anchor the new experiment to the last complete weight state.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_what_must_be_known"
sys.path.insert(1,str(PARENT))
import source61 as base
from source61 import require,pin,checksum
from run61 import READER as OLD

seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {f:pin(HERE/f) for f in names}
