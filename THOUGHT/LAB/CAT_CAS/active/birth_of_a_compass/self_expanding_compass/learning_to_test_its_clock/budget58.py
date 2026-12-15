"""Exhibit complete words indistinguishable after any single omission. Check the tree bound.

FRAME: bridge
CONSTRUCTION INPUTS: inherited sensor and opening, synthetic signs and erasures, current paid evidence
VERIFICATION INPUTS: fresh solver schedules, target signs and competing buyers
CARRIER: catalytic_tape
REPRO: python -B run58.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an experiment to question the coordinate system itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded signed returns on finite balanced rows
"""
from source58 import HERE,require,fetch
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "0dec73da437991731cb6ca260c97731dd857635f02897d72ba7b9e7fe1d2914c"


def proofs():
    src = (HERE/"Budget.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("length < 2^d","length < 3^d"),("report s x = report s y","report s x = report s x"),
                ("m < 2^d","m < 3^d"),("447 <","147 <")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Budget58.")==4 and "sorry" not in r.compiler_output,
            str((r.audit_errors,r.compiler_output[:720])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def pair(h,k,dates,drop):
    # Construct two complete period words without the policy or graph
    # solver. Form equalities by joining indices on all retained dates.
    root = list(range(h+k))
    def find(i):
        while root[i]!=i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for t in [0,1,*dates]:
        if t!=drop:
            root[find(t%h)] = find(h+t%k)
    if drop is None:
        require(find(0)==find(1),"no clash")
        return
    x = [int(find(i)==find(0)) for i in range(h)]
    y = [int(find(h+i)==find(0)) for i in range(k)]
    require(x[:2]==y[:2]==[1,0] and [t for t in dates if x[t%h]!=y[t%k]]==[drop],
            "bad witness")


if __name__=="__main__":
    proofs()
    data,_ = fetch("compact58")
    for name,row in data["rows"].items():
        h,k,dates = row["h"],row["k"],row["dates"]
        d = row["policy"]["depth"]
        require(2**(d-1)<=len(dates)<2**d,"wrong depth")
        for t in [None,*dates]:
            pair(h,k,dates,t)
        print(name,"omission witnesses",len(dates),"depth",d,flush=True)
