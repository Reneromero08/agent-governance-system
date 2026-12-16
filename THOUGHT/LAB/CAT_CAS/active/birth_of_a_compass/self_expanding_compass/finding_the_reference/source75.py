"""Extend the Reader 74 reversible packet chain. Lock code before grading.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from pathlib import Path
from types import FunctionType
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"learning_which_failures_to_reuse"
sys.path.insert(1,str(OLD))
import source74 as prior
from source74 import require,pin

KEY = "ac41a468576c79901cbcab000c6a5702763056e1c92f5879287b327bf2dbd072"
seal = FunctionType(prior.seal.__code__,dict(prior.seal.__globals__,HERE=HERE))
fetch = FunctionType(prior.fetch.__code__,dict(prior.fetch.__globals__,HERE=HERE))


def sources():
    assert pin(OLD/"study74.holo")==KEY
    names = ("protocol.md","reader75.py","panels75.py","construct75.py","score75.py",
             "source75.py","tests75.py","run75.py")
    return dict(parent=KEY,prior=prior.sources(),here={k:pin(HERE/k) for k in names})
