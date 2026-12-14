"""Verify the abstract register semantics of the program that the child read.

FRAME: calibration
CONSTRUCTION INPUTS: decoded byte program, locked statement and supplied algebra laws
VERIFICATION INPUTS: FormalGen, Lean, statement-change rejection and source hashes
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, request an operation when observed replies contradict the old representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite black-box relations and transferable observation programs
"""
import sys
from sensor import require
from history38 import HERE
from inherit38 import seal, source
from test38 import MODEL, cold

LOCK = "80066b84ee8349363ee415fab57750e1393e4f5db289a25039d18f1357790433"


def certify(code, mode):
    # The proof is specific to this instruction. Scan 10 removes blanks,
    # reverses and drops one. Register 0, terms 7, test 0, fold-any,
    # invert result, return false on empty input. The model uses sets as
    # predicates. The implementation bridge is checked by tests, not Lean.
    require(code==(10,0,7,0,0,1,0), "the theorem is inapplicable")
    sys.path.insert(0,str(HERE.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (
        certify_lean_source, extract_locked_skeleton, verify_repair_preserves_lock)
    text = (HERE/"Distinguish.lean").read_text()
    skeleton, pin = extract_locked_skeleton(text)
    require(skeleton.count("<PROOF_SLOT:")==7 and pin==LOCK, "statement drift")
    broken = text.replace("pass g xs \u2194 minimal","pass g xs \u2192 minimal")
    require(not verify_repair_preserves_lock(skeleton,broken)[0], "failed negative control")
    result = certify_lean_source(text, original_locked_source=skeleton)
    require(result.passed and result.status=="lean_kernel_verified",
            (result.audit_errors,result.compiler_output[:1024]))
    require(result.compiler_output.count("'Reader38.")==7, "missing axiom report")
    print(result.status, result.compiler_output.splitlines()[-1], flush=True)
    return seal("proof38.holo",mode,dict(instruction=code, reader=MODEL, lock=pin,
       status=result.status, declarations=result.compiler_output.splitlines(),
       statement_mutation_rejected=True, certificate=result.certificate_sha256,
       sources=source("proof38.py","Distinguish.lean","sensor.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]), "record or check")
    certify(cold()[1], sys.argv[1])
