"""Verify exact residue masks, conditional coding, choice and formal statements.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from random import Random
from source55 import HERE,require,fetch,checksum,anonymous
from reference55 import oracle,edges
from sparse55 import Local
from audit54 import independent
from family54 import Buyer
from math import gcd
from run55 import SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "acacfdccaad9b4342b33a5ad3f69f43ec156e8e4d21accd607540841957930a0"


def lean():
    src = (HERE/"Local.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("Bool.xor","Bool.and"),("j = k then","j > k then"),
                ("j \u2260 k","j = k"),("\u00ac\u2203 f k","\u2203 f k")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Local55.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    targets = tuple(range(11,16))
    total = checks = 0
    for d,p in product(range(1,5),(1,-1)):
        for signs in product((0,1,-1),repeat=5):
            events = [(t,x) for t,x in zip((0,1,3,5,7),signs,strict=True) if x]
            ms = (2,3)
            ref = oracle(d,p,ms,events,targets)
            subject = Local(d,p,ms,Counter(),11,5)
            for t,x in events:
                if not subject.add(t,x):
                    break
            count = subject.alive<<(d-subject.occupied)
            require(count==sum(ref.values()),"multiplicity")
            if count:
                for k,t in enumerate(targets):
                    options = {v[k] for v in ref}
                    require(subject.value(t)==(next(iter(options)) if len(options)==1 else 0),"vote")
                    checks += 1
            forecast = list(next(iter(ref))) if len(ref)==1 else None
            require(subject.forecast()==forecast,"unanimity")
            total += 1
    require(sum(oracle(2,1,(2,),[(0,1),(2,-1)],()).values())==4,"free sign")
    require(not oracle(2,1,(2,),[(0,1),(2,-1),(1,1),(3,-1)],()),"two conflicts")
    obs = [(t,(-1)**(t//9)) for t in (0,1,2,9,10,11,18,19)]
    require(edges(obs,3,-1)==(0,5,7,0) and edges(obs,9,-1)==(5,5,7,0),"dependence")
    print("explicit fillings",total,"conditional outputs",checks,flush=True)


def compare():
    rng = Random(554160)
    n = probes = 0
    for d,p in product((1,7,57,91,112,127,159,178,213,319,320,638,639),(1,-1)):
        for i in range(10):
            ms = tuple(m for m in range(2,6) if m*d<=639)
            ref = Buyer(d,p,ms,Counter())
            subject = Local(d,p,ms,Counter())
            base = [rng.choice((1,-1)) for _ in range(d)]
            width = rng.choice(ms)*d if ms else d
            r = rng.randrange(width) if i%2 and ms else -1
            for t in sorted(rng.sample(range(4095),384)):
                x = base[t%d]*p**(t//d%2)*(-1 if t%width==r else 1)
                if i%3==0 and rng.random()<0.05:
                    x *= -1
                n += 1
                require(ref.add(t,x).bit_count()==subject.add(t,x),"prefix population")
                if not subject.alive:
                    break
                for u in (rng.randrange(4095),rng.randrange(4096,4224)):
                    require(ref.value(u)==subject.value(u),"prediction")
                    for share in (1,2,4):
                        require(ref.query(u,share)==subject.query(u,share),"query")
                        probes += 1
            require(ref.forecast()==subject.forecast(),"forecast")
    print("global reference prefixes",n,"queries",probes,flush=True)


def weight(events,d,p,ms):
    count = independent(events,d,p,ms,())[0]
    capacity = 1+sum(d*m for m in ms if d*m<=639)
    return [count,capacity*2**len({t%d for t,x in events})]


def score(head,full,d,p,ms,a):
    b = weight(full,d,p,ms)
    n = len(full)-len(head)
    if not b[0]:
        return -n
    # Floor the ratio of integer counts directly after scaling by 4^n.
    return max(-n,((b[0]*a[1]*4**n)//(b[1]*a[0])).bit_length()-1-n)


def school():
    obj,ref = fetch("school55")
    histories,grammar,bill = anonymous()
    ms,threshold = grammar
    require(ref==SCHOOL and obj["bill"]==bill and checksum(histories)==obj["histories"],"receipts")
    data = obj["study"]
    rng = Random(553695)
    total = checked = 0
    votes = [Counter(),Counter()]
    for j,k,(d,p),a,base,alts in data["certificates"]:
        full = histories[j]
        head = full[:k]
        require(edges(head,d,p)[0]>=threshold and len(full)-k>=threshold,"lag support")
        signs = [x for t,x in full[k:]]
        rng.shuffle(signs)
        null = head+tuple((t,x) for (t,_),x in zip(full[k:],signs,strict=True))
        for ratio,w,s,b,values in [([1,1],d,p,a,base),*alts]:
            g = gcd(w,d)
            require(ratio==[w//g,d//g] and s**(d//g)==p**(w//g),"orientation")
            require(weight(head,w,s,ms)==b and b[0],"likelihood")
            require(values==[score(head,T,w,s,ms,b) for T in (full,null)],"tail bits")
            checked += 2
        if j%2==0:
            from fractions import Fraction
            for col in range(2):
                if alts:
                    pick = max(alts,key=lambda row:(row[4][col],Fraction(*row[3])))
                    if pick[4][col]>base[col]:
                        votes[col][tuple(pick[0])] += 1
        total += 1
    for col,label in enumerate(("votes","null")):
        require(votes[col]=={tuple(k):n for k,n in data[label]},"ballots")
    print("replayed lessons",total,"independent tail scores",checked,flush=True)


if __name__=="__main__":
    lean()
    small()
    compare()
    school()
