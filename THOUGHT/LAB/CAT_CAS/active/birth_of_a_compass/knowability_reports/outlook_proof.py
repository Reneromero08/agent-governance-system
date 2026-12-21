"""FormalGen boundary for the finite witnessed gain, independent of learned estimates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_outlook.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing delayed credit for self-generated string programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline tasks on real file names, no hardware claim
"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[3]))
from FORMALGEN.formalgen.lean_certifier import (
    extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock)

LOCK = 'fe80bf378b9e1f72f7ac0a2ded794aae0273daecb43043c9bd8eaded75074061'


def proof():
    text = (ROOT/'Outlook.lean').read_text()
    frozen, pin = extract_locked_skeleton(text)
    assert pin == LOCK and frozen.count('<PROOF_SLOT:')==3
    false_version = text.replace('cost base \u2264 cost (best cost base possible)',
                                 'cost base \u2265 cost (best cost base possible)')
    assert false_version != text and not verify_repair_preserves_lock(frozen,false_version)[0]
    result = certify_lean_source(text,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Outlook.")==3 and 'sorry' not in result.compiler_output
    print(pin, result.certificate_sha256, result.status, 'mutation rejected')
    print(result.compiler_output)


if __name__=='__main__':
    assert __debug__
    proof()
