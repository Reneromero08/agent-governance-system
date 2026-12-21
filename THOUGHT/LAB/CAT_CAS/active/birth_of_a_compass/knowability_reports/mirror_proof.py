"""Verify anonymous answer uncertainty and relational prediction.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def proof():
    source = (ROOT/'Mirror.lean').read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin=='3209fd04c2262c8a49bc5ba2598477a13095f4e3f3ea84768830de0202a3baae'
    assert lock.count('<PROOF_SLOT:')==2
    mutant = source.replace('reply w a \u2260 reply w b := by','reply w a = reply w b := by')
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Mirror.")==2 and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    proof()
