"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: visible rows, inherited calibration, goal, two local readings, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run82.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise action rankings after a failed experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

code = (here/"Fallback.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "af4726e1d02f913a15849df2bf8fe66c70654351397192a2b2299738b2d361e3": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 2: raise ValueError(outline)
for a,b in [("a=A", "a=A+1"), ("w*v", "w*u")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Fallback82.")!=2:
    raise ValueError(r.status)
