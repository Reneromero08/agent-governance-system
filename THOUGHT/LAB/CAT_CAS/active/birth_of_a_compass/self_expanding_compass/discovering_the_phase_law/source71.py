"""Cold-load the inherited pages and verify the prior payloads.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_to_break_a_symmetry"
sys.path.insert(1,str(PARENT))
import source70 as prior
from source70 import require,pin

seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))
KEYS = dict(weights70="c578da91297a10e70efd57f6b64e8cc9c076cc0455f1e4fd057bdd5fcbac8aac",
            decisions70="578b26cc87ef6628a0287a33f02f5323dec2c49507820c8899d7cbaa2aecbee3",
            results70="e631e46cd5ccd27b95fc4fce04422437d3d3fbadfe4944cd3bd9c49482f336c1")


def sources():
    files = ("source71.py","run71.py","sweep71.py","discover71.py","deploy71.py",
             "replay71.py","protocol.md","test71.py")
    require(all(pin(PARENT/(name+".holo"))==v for name,v in KEYS.items()),"parent")
    return dict(here={f:pin(HERE/f) for f in files},inherited=prior.inputs(),parent=KEYS)
