"""Keep the parent packets, code and the frozen study verifiable.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous agreement grids, public row families, parent program, permitted repairs and sampled witness pairs
VERIFICATION INPUTS: sealed decisions, complete drifts, one substitution anywhere, rival policies and restoration
CARRIER: catalytic_tape
REPRO: python -B run73.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can a reader learn which constraints to preserve during repair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic instruments with an opaque calibration channel and a reversible neural register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"choosing_which_symmetry_to_keep"
sys.path.insert(1,str(PARENT))
import source72 as prior
from source72 import require,pin

seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))
KEY = "26db64713a8341cbb9d9f66c88867d224edf92756ddf528dbe56c69f9c01c6b3"


def sources():
    assert pin(PARENT/"learner72.holo")==KEY
    current = ("protocol.md","induce73.py","matrix73.py","menu73.py","policy73.py",
               "worlds73.py","source73.py","run73.py","score73.py","train73.py","tests73.py")
    return dict(parent=KEY,prior=prior.sources(),external={
        k:pin(PARENT/k) for k in ("repair72.py","audit72.py")},
        here={k:pin(HERE/k) for k in current})
