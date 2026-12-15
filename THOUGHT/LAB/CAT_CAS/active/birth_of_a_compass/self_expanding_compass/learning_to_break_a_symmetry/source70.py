"""Bind the parent instructions, journal and grammar before any trials.

FRAME: bridge
CONSTRUCTION INPUTS: public families, ternary response, permitted contacts, anonymous pre-drift phase switches and budgets
VERIFICATION INPUTS: sealed decisions, prior trials, fresh rigs, all shared rotations and single faults, rival instruments and rollback
CARRIER: catalytic_tape
REPRO: python -B run70.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader diagnose an invisible direction and synthesize a different measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase instruments with an explicit pre-drift switch bank and a reversible neural register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent/"learning_from_its_own_discoveries"
sys.path.insert(1,str(PARENT))
import source69 as parent
from source69 import require,pin,digest

seal = FunctionType(parent.seal.__code__,dict(parent.seal.__globals__,HERE=HERE))
fetch = FunctionType(parent.fetch.__code__,dict(parent.fetch.__globals__,HERE=HERE))
OLD = dict(weights69="6bf07fe8820e0213b59622046d9f4076b4b3700ffe4cdb96e8896c60a64af2aa",
           chains69="94517180c66be4497bd8b4bac51050fde7bd3a1783861bd7b33e748897309911",
           results69="875436eb54d92cd5c74e082786c89240ac68609b85c62e58b62cf2ebb7f6dad8")


def inputs():
    names = ("protocol.md","source70.py","rig70.py","reader70.py","run70.py",
             "test70.py","score70.py","controls70.py")
    inherited = parent.hashes("register69.py","induce69.py","obstruction69.py","sensor69.py",
                              "verify69.py","chambers69.py","tally69.py","source69.py")
    require(all(pin(PARENT/(name+".holo"))==sha for name,sha in OLD.items()),"parent")
    return dict(old=OLD,inherited=inherited,here={n:pin(HERE/n) for n in names})
