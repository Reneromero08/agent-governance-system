"""Match the sealed circuit to its Lean decoding and check both locks.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product

from link45 import HERE, fetch, require, pin
from pair45 import ACTION
from synthesize45 import act, bits
from verify45 import extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source

LOCK = "e80a00b97048a9382d170767cc74328acfcc03f787a3eb526697dde577fc41b6"


def validate():
    obj,ref = fetch("actions45")
    require(ref==ACTION and obj["files"]["synthesize45.py"]==pin(HERE/"synthesize45.py"),
            "circuit source")
    terms = obj["fit"]["terms"]
    require(terms==[3,16] and obj["images"]==[[16,[-1]],[17,[1]]],"different program or arms")
    patterns = set()
    for p,q,v in product((-1,1),range(8),range(8)):
        patterns.add(bits(p,q,v))
        a = act(terms,p,q,v)
        require((2*a-33)*(p**q)==(-1 if v%2==0 else 1),"orientation")
        for remove in terms:
            simpler = [m for m in terms if m!=remove]
            if q==1 and p==-1 and v==1:
                require(act(simpler,p,q,v)!=a,"term is dispensable")
    require(patterns==set(range(128)),"missed circuit input")
    src = (HERE/"Opportunity.lean").read_text()
    skeleton,sha = extract_locked_skeleton(src)
    mutant = src.replace("(pick p r (!v))","(pick p r v)")
    require(sha==LOCK and skeleton.count("<PROOF_SLOT:")==4 and
            not verify_repair_preserves_lock(skeleton,mutant)[0],"unlocked theorem")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Opportunity.")==4 and "sorry" not in r.compiler_output,
            str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"inputs",len(patterns),"mutant rejected")


if __name__=="__main__":
    validate()
