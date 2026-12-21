"""Check the accessible constant and support equivalences with FormalGen.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on synthetic sliding boards
CARRIER: catalytic_tape
REPRO: python3 -B audit_aperture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing active observation with reversible moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def proof():
    source = (ROOT/'Aperture.lean').read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin=='eeda08acbf0cc0fd965ba2ec2df47a6a4155e1eb1db2bf9c04c9b4aaec7682fa'
    assert lock.count('<PROOF_SLOT:')==2
    mutant = source.replace('f root - g root','0',1)
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Aperture.")==2 and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    proof()
