"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register
"""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

code = (here/"Omission.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "79f28e3b093c1c57b59a40e19af3357dd867047aac12dde3c190ab1209f672da": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 2: raise ValueError(outline)
for a,b in [("support i :=", "support i \u2192 False :="),("n / 2 \u2264 k","n / 2 < k")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Omission80.")!=2:
    raise ValueError(r.status)
