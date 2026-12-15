"""Verify the exact exposure theorem, its finite instances and the training records.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run48.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a buyer from uncertainty before any warmup
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from transfer48 import fetch,require,pin,PREV,HERE
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from buyer48 import opening,decode
from adversary48 import test,worst
from fit48 import sources
from run48 import READER

LOCK = "2216b6f2b7021ced0131296b61e1e520287a6b518c800414b695d85b68ac42a5"


def proof():
    src = (HERE/"Exposure.lean").read_text()
    skeleton,digest = extract_locked_skeleton(src)
    require(digest==LOCK and skeleton.count("<PROOF_SLOT:")==5,"lock drift")
    for old,new in (("min a b","max a b"),("decide (b < a)","decide (a < b)"),
                    ("i.val.testBit 6","i.val.testBit 5"),("Fin 256","Fin 255")):
        candidate = src.replace(old,new)
        require(candidate!=src and not verify_repair_preserves_lock(skeleton,candidate)[0],
                "changed statement")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Exposure.")==5 and "sorry" not in r.compiler_output,
            str((r.audit_errors,r.compiler_output[:1000])))
    print(r.status,r.certificate_sha256,"4 mutations rejected",flush=True)
    print(r.compiler_output,flush=True)


def folded(signs):
    """Fold a contiguous calendar by striding, independent of the learner's oracle."""
    candidates = []
    for d in range(1,57):
        for p in (-1,1):
            gaps = [sum(row*p**turn for turn,row in enumerate(signs[j::d])) for j in range(d)]
            # max over cell signs of absolute imbalance gives twice the lost minority.
            floor = (len(signs)-sum(map(abs,gaps)))//2
            cells = [1 if g<0 else -1 for g in gaps]
            actual = sum(s==cells[t%d]*p**(t//d) for t,s in enumerate(signs))
            require(floor==actual,"unattained floor")
            candidates.append((floor,d,p,cells))
    return min(candidates)


def check():
    obj,sha = fetch("school48")
    reader,ref = fetch("reader48")
    require(reader["lesson"]==sha and READER==ref and obj["source"]==reader["source"]==PREV
            and obj["files"]==reader["files"]==sources() and
            reader["writer_code"]==pin(HERE/"ninth48.py"),"lineage")
    study = obj["lesson"]
    atoms,plan = decode(study["message"])
    require(plan==study["winner"] and atoms==study["sensor"]["atoms"] and
            all(a==atoms for a in study["sensor"]["heldout"]),"different program")
    require(plan[3]==[1,80,128],"circuit changed")
    for t in range(256):
        bit = t&1 ^ ((t>>4)&(t>>6)&1) ^ (t>>7)
        require(opening(t,plan[3])==16+bit,"circuit")
    for item in study["path"]:
        for n,row in zip((191,128,96),item["rivals"],strict=True):
            answer = folded([2*opening(t,item["code"])-33 for t in range(n)])
            require(list(answer)==row,"generated exercise")
    for cap in (102,160,256,384):
        shots = cap-plan[2]-1
        agenda = [(i,opening(i,plan[3])) for i in range(shots)]
        result = folded([2*a-33 for t,a in agenda])
        require(result==worst(agenda),"mismatch")
        print("cap",cap,"blank opening",shots,"worst",result[:3])


if __name__=="__main__":
    proof()
    test()
    check()
