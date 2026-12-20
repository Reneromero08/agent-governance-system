"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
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

code = (here/"Consequence.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "97e50de19794d83737970464fbb6280b5bc86421281a0a075e09c0e5916a9024": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 3:
    raise ValueError(outline)
for a,b in [("m \u2208 l.filter p :=", "m \u2208 l :="),
            ("= actual :=", "= a :="), ("choose false \u2260", "choose true \u2260")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Consequence78.")!=3:
    raise ValueError(r.status)
