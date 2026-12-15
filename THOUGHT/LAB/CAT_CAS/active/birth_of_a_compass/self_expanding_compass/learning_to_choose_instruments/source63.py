"""Bind receipts to the inherited apparatus and the current local programs.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_invent_measurements"
sys.path.insert(1,str(PARENT))
import source62 as parent
from source62 import require,pin,checksum
from run62 import READER as OLD

seal = FunctionType(parent.seal.__code__,dict(parent.seal.__globals__,HERE=HERE))
fetch = FunctionType(parent.fetch.__code__,dict(parent.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {f:pin(HERE/f) for f in names}
