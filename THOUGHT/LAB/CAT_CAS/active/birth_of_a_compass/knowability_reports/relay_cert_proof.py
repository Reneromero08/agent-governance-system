"""FormalGen checks local role and disagreement implications.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def proof():
    source = (ROOT/'RelayCert.lean').read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin=='fbf089444693c6ab72252bf0225c284d2a349a191d80148c4469cca6c62c1934'
    assert lock.count('<PROOF_SLOT:')==3
    mutant = source.replace('actual = chosen := by','actual = actual := by')
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'RelayCert.")==3 and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    proof()
