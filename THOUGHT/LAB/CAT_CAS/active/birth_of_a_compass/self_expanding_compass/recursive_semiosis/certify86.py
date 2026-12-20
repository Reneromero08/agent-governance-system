"""Check a conditional guarantee independently of the simulator.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run86.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, anticipate the repair cost of merging failure patterns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from pathlib import Path
import sys
here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[4]))
from FORMALGEN.formalgen.lean_certifier import (
    certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)

code = (here/"OmissionCost.lean").read_text()
outline,key = extract_locked_skeleton(code)
print(key)
if key != "ac9ae336455e60f86171fb7fda580ac90d4fa41a7b5dd9880627642b318854be": raise ValueError(key)
if outline.count("<PROOF_SLOT:") != 2: raise ValueError(outline)
for a,b in [("min a b","min a 0"), ("g i = g y","g i = g x")]:
    if verify_repair_preserves_lock(outline,code.replace(a,b,1))[0]:
        raise ValueError(a)
r = certify_lean_source(code,original_locked_source=outline)
print(r.status,r.certificate_sha256,r.compiler_output[:1500])
if not r.passed or r.compiler_output.count("'Cost86.")!=2:
    raise ValueError(r.status)
