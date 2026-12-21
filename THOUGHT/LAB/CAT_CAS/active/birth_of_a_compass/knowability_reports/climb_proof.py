"""FormalGen boundary for the detour proof rule, independent of search outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[3]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = 'c0fabc5536d0a3068a9bdd5d7305f07714333636dc7b29a4deac5ef217ca2e45'


def proof():
    text = (ROOT/'Climb.lean').read_text()
    frozen, pin = extract_locked_skeleton(text)
    assert pin == LOCK and frozen.count('<PROOF_SLOT:')==2
    false_version = text.replace('h x + k', 'h x + k + 1', 1)
    assert false_version != text and not verify_repair_preserves_lock(frozen,false_version)[0]
    result = certify_lean_source(text,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Climb.")==2 and 'sorry' not in result.compiler_output
    print(pin, result.certificate_sha256, result.status, 'mutation rejected')
    print(result.compiler_output)


if __name__=='__main__':
    assert __debug__
    proof()
