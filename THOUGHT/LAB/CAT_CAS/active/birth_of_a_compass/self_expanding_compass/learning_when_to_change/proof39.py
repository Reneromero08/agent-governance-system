"""Check the selected join against a locked theorem about position subsets.

FRAME: calibration
CONSTRUCTION INPUTS: decoded instruction, associative and commutative addition with cancellation
VERIFICATION INPUTS: FormalGen statement lock, proof kernel, axiom reports and tamper control
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import sys
from operator39 import HERE, OLD, JOINS, EXPRESSIONS, require
from grade39 import MODEL,cold
from reader39 import digest, seal, sources

LOCK = "e496b61d503bbc080b5695d48df0d6fc595acdb8fa36eb17f60f9a0a71971532"


def certify(mode,recovered):
    (_,code),(rule,_,_),_ = recovered
    require(code==(10,0,7,0,0,1,0) and rule==62 and JOINS[rule]==(7,1,1,0)
            and EXPRESSIONS[7]==(0,1),"theorem inapplicable")
    sys.path.insert(0,str(HERE.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (certify_lean_source,
        extract_locked_skeleton, verify_repair_preserves_lock)
    parent = OLD/"Distinguish.lean"
    text = parent.read_text()+(HERE/"Join.lean").read_text().replace("import Distinguish\n","")
    skeleton,pin = extract_locked_skeleton(text)
    require(pin==LOCK and skeleton.count("<PROOF_SLOT:")==13,"statement drift")
    broken = text.replace("hit62 g l r) \u2194 minimal","hit62 g l r) \u2192 minimal")
    require(text!=broken and not verify_repair_preserves_lock(skeleton,broken)[0],"tampering")
    result = certify_lean_source(text,original_locked_source=skeleton)
    require(result.passed and result.status=="lean_kernel_verified",
           (result.audit_errors,result.compiler_output[:1024]))
    require(result.compiler_output.count("'Reader38.")==13, "missing declaration")
    print(result.status, result.compiler_output.splitlines()[-1],flush=True)
    return seal("proof39.holo",mode,dict(lock=pin,parent=digest(parent.read_bytes()),reader=MODEL,
          rule=rule,status=result.status,certificate=result.certificate_sha256,
          declarations=result.compiler_output.splitlines(),statement_mutation_rejected=True,
          inputs=sources("Join.lean","proof39.py","grade39.py")))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    certify(sys.argv[1],cold())
