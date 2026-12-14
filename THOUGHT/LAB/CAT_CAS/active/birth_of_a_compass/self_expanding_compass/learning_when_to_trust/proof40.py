"""Check the identity behind the generated lag tests and the rolling window.

FRAME: calibration
CONSTRUCTION INPUTS: selected positive triple indices and the recovered lag equation
VERIFICATION INPUTS: pinned FormalGen skeleton, Lean kernel, mutation and axiom reports
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import sys
from trust40 import HERE,require
from lag40 import infer
from grade40 import MODEL,cold,seal,sources

LOCK = "d2b6141b712ff9803f18e33fa9d8d764c004087b8261ac1723874434a9f0bfe7"


def proof(mode,data):
    rule = infer(data[2])
    require(rule["p"]==rule["q"]==1,"lag equation")
    sys.path.insert(0,str(HERE.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (certify_lean_source,
        extract_locked_skeleton,verify_repair_preserves_lock)
    text = (HERE/"Agreement.lean").read_text()
    skeleton,pin = extract_locked_skeleton(text)
    require(skeleton.count("<PROOF_SLOT:")==4 and pin==LOCK,"statement")
    mutation = text.replace("= (n : Int) * h 0","= (n : Int) * h 1")
    require(text!=mutation and not verify_repair_preserves_lock(skeleton,mutation)[0],"tampering")
    result = certify_lean_source(text,original_locked_source=skeleton)
    require(result.passed and result.status=="lean_kernel_verified",
            (result.audit_errors,result.compiler_output[:1024]))
    require(result.compiler_output.count("'Delay.")==4 and "sorry" not in result.compiler_output,
            "missing statements")
    print(result.status,result.compiler_output.splitlines()[-1],flush=True)
    return seal("proof40.holo",mode,dict(reader=MODEL,law=rule,lock=pin,status=result.status,
                   statements=result.compiler_output.splitlines(),certificate=result.certificate_sha256,
                   mutation_rejected=True,inputs=sources("proof40.py","Agreement.lean","lag40.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    proof(sys.argv[1],cold())
