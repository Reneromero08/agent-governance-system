"""Kernel checks for local identities in the order and capacity arguments.

FRAME: readout
OFF-FRAME: finite sign consequences of the learned accumulator under monotone readout ambiguity
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error juniper_kernel.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use learned coordinates to synthesize contradictions in competing history laws
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact mathematical source and archived software signs only
"""
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    text = (ROOT/'Juniper.lean').read_text()
    frozen,pin = extract_locked_skeleton(text)
    assert pin=='621820563e688a14878c6dc975716a475fa1d5fad86046555310cf04fdae2f20'
    assert frozen.count('<PROOF_SLOT:')==4
    mutant = text.replace('d*a-b*c','d*a+b*c')
    assert mutant!=text and not verify_repair_preserves_lock(frozen,mutant)[0]
    result = certify_lean_source(text,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Juniper.")==4 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    assert __debug__
    proof()
