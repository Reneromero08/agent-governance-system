"""FormalGen checks batch signatures, capacity loss and alarm impossibility.

FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def proof():
    source = (ROOT/'Bough.lean').read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin=='a774ef0b3e8ad853ea3d62523b4736cb8ea98e0b7d627e6109797e10ed7e9cd5'
    assert lock.count('<PROOF_SLOT:')==3
    mutant = source.replace('3 * 2^(n+2) := by','4 * 2^(n+2) := by')
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Bough.")==3 and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    proof()
