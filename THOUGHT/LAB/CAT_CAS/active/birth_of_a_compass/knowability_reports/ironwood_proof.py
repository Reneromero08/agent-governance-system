"""Kernel checks for local additive steps and the conditional pulse budget.

FRAME: readout
OFF-FRAME: sign identification in the learned adapter coordinates with exact and approximate actuation
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error ironwood_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate a falsification experiment from a learned calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: mathematical certification on a finite grid only, no hardware or deployment claim
"""
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    text = (ROOT/'Ironwood.lean').read_text()
    frozen,pin = extract_locked_skeleton(text)
    assert pin=='1994a2990235bae1cc8181e770059ac2e251827dffc9eeeade38fdb626bc47f6'
    assert frozen.count('<PROOF_SLOT:')==6
    mutant = text.replace('a+b+c-d<0','a+b+c-d>0')
    assert mutant!=text and not verify_repair_preserves_lock(frozen,mutant)[0]
    result = certify_lean_source(text,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Ironwood.")==6 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    assert __debug__
    proof()
