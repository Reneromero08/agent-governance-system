"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: visible source rows, source action and feedback, then fresh state and changed goal, supplied law prior
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run84.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer one failed intervention across states and roles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

code = (here/"Transfer.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "05e26dafed1c63d6fe1b92cbbffeb1feb549cfc137d244fef93a8ac59b324c9e": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 2: raise ValueError(outline)
for a,b in [("0 < c","0 = c"), ("b*g j","b*f j")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Transfer84.")!=2:
    raise ValueError(r.status)
