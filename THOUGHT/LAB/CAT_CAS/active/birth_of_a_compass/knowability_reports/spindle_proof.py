"""FormalGen checks the conditional transport and erasure laws.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B audit_spindle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing learning which experiments to compose
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def proof():
    source = (ROOT/'Spindle.lean').read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin=='fca5d6704e77a8a8ca05436e65f364b0b4d17332ff0822c531a8c7bac1264b03'
    assert lock.count('<PROOF_SLOT:')==2
    mutant = source.replace('observe (mate b) (edit w)','observe (mate a) (edit w)',1)
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Spindle.")==2 and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    proof()
