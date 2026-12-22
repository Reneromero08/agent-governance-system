"""Check the general restricted-closure certificate outside the empirical loop.

FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_interlock.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from climb_proof import ROOT, extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


if __name__ == '__main__':
    assert __debug__
    src = (ROOT/'Interlock.lean').read_text()
    lock, pin = extract_locked_skeleton(src)
    assert pin == '7cf2c297a314bf0862e78710c4707626ffa726d38917eeca33ace82f599f41ee'
    bad = src.replace('C (f i x y)', 'C (f i y x)')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert "'Interlock.certificate' does not depend on any axioms" in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)
