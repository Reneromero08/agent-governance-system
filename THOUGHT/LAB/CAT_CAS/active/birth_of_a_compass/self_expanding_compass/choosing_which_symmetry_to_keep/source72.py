"""Bind the actual previous programs and the frozen execution sources.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"discovering_the_phase_law"
sys.path.insert(1,str(PARENT))
import source71 as prior
from source71 import require,pin

seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))
PARENT_KEY = "849edf0d1c45d32b184c53da87f00ab1b4c1137b5ec48b1cd01f92730e22db53"


def sources():
    names = ("protocol.md","tiny72.py","worlds72.py","rules72.py","reader72.py","expert72.py",
             "run72.py","grade72.py","source72.py","policy72.py","tests72.py")
    require(pin(PARENT/"school71.holo")==PARENT_KEY,"ancestor")
    return dict(parent=PARENT_KEY,prior=prior.sources(),here={n:pin(HERE/n) for n in names})
