"""Bind the inherited code and the current experiment before opening test families.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_what_to_preserve"
sys.path.insert(1,str(PARENT))
import source73 as prior
from source73 import require,pin

seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))
KEY = "7da46ad2df034069b28b1f8f5761a8208317f4d7124f200b6bf68b9427dd1722"


def sources():
    assert pin(PARENT/"learning73.holo")==KEY
    names = ("protocol.md","panel74.py","orbits74.py","rank74.py","blind74.py",
             "search74.py","score74.py","source74.py","run74.py","tests74.py")
    return dict(parent=KEY,prior=prior.sources(),external={
        k:pin(PARENT/k) for k in ("audit73.py","reuse73.py")},
        here={k:pin(HERE/k) for k in names})
