"""Bind a new reader to its physical parent and the programs which produced it.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"inventing_a_reference"
sys.path.insert(1,str(PARENT))
import source60 as base
from source60 import require,pin,checksum,inspect,WINDOW,HORIZON
from run60 import files as previous,READER as OLD

seal = FunctionType(base.seal.__code__,dict(base.seal.__globals__,HERE=HERE))
fetch = FunctionType(base.fetch.__code__,dict(base.fetch.__globals__,HERE=HERE))


def hashes(*names):
    return {f:pin(HERE/f) for f in names}


def school_files():
    return dict(source=previous(),training=hashes("source61.py","induct61.py","search61.py"))
