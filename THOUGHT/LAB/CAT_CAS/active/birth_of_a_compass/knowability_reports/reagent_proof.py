"""Check the post hoc characterization of observational equivalence.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from climb_proof import ROOT, extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def prove():
    src = (ROOT/'Reagent.lean').read_text()
    lock, pin = extract_locked_skeleton(src)
    assert pin == '1cb32a1c8ffd8149063683b70f6833f7b5600820b8199eecc818fa02be3c2228'
    bad = src.replace('F x y = G x y', 'F x y = G y x')
    assert src != bad and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert "'Reagent.access' does not depend on any axioms" in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    prove()
