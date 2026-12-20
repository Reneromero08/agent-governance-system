"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

code = (here/"Relabel.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "f0eed1b5ee19deef59badf6909b8011bdc06d628c91af049f07499f1bc31f337": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 3: raise ValueError(outline)
for a,b in [("e (inv x)","e (e x)"), ("x = z","x = y"), ("target = false :=", "target = true :=")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Relabel85.")!=3:
    raise ValueError(r.status)
