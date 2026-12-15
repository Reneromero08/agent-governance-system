"""Compare shortest fixed tests to complete words, then check an adaptive separation.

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
from itertools import product,combinations
from functools import lru_cache
from collections import Counter
from math import gcd,inf
from source58 import HERE,require
from graph58 import phase,shortest
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "da2754b65aa72932ed722d2696a30e1cb14c87ae3812e7b57f5369b1a0a0d158"


def proofs():
    src = (HERE/"Pivot.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("ab (four b)","ac (four b)"),("three a \u2260","three a ="),
                ("(four b) = false","(four b) = true"),("s a \u2260","s a =")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Pivot58.")==4 and
            r.compiler_output.count("does not depend on any axioms")==4,
            str((r.audit_errors,r.compiler_output[:720])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def signs():
    cases = 0
    for h,k,p,q in product(range(1,640),range(1,640),(-1,1),(-1,1)):
        g = gcd(h,k)
        ok = [(g,r) for r in (1,-1) if r**(h//g)==p and r**(k//g)==q]
        require(ok==([phase(h,p,k,q)] if phase(h,p,k,q) else []),"orientation")
        cases += 1
    print("gauges",cases,flush=True)


def fixed(a,b,dates):
    for size in range(len(dates)+1):
        for subset in combinations(dates,size):
            mask = sum(1<<t for t in subset)
            if {x&mask for x in a}.isdisjoint(y&mask for y in b):
                return size
    return inf


def adaptive(a,b,dates):
    @lru_cache(None)
    def best(i,left,right):
        if not left or not right:
            return 0
        if i==len(dates):
            return inf
        def branch(words,x):
            return tuple(w for w in words if (w>>dates[i])&1==x)
        ask = 1+max(best(i+1,branch(left,x),branch(right,x)) for x in (0,1))
        return min(ask,best(i+1,left,right))
    answer = best(0,a,b)
    best.cache_clear()
    return answer


def family(events,h,p):
    def sign(bits,t):
        return (1 if bits>>(t%h)&1 else -1)*p**(t//h%2)
    return tuple(sum((sign(b,t)>0)<<t for t in range(10))
                 for b in range(1<<h) if all(sign(b,t)==x for t,x in events))


def examples():
    checked = Counter()
    pairs = list(product(range(1,6),(-1,1)))
    for raw in product((-1,0,1),repeat=3):
        events = [(j,x) for j,x in enumerate(raw) if x]
        pool = {(h,p):family(events,h,p) for h,p in pairs}
        for (h,p),(k,q) in combinations(pairs,2):
            a,b = pool[h,p],pool[k,q]
            if not a or not b or not phase(h,p,k,q):
                continue
            for mask in range(32):
                dates = [3+j for j in range(5) if mask>>j&1]
                path = shortest(events,h,p,k,q,dates)
                length = len(path) if path else inf
                require(length==fixed(a,b,dates),"fixed optimum")
                require(not path or (set(path)<=set(dates) and fixed(a,b,path)==length),"path")
                depth = adaptive(a,b,dates)
                require(depth<=length and (depth==inf)==(length==inf),"policy")
                checked.update(cases=1,possible=int(bool(path)),gain=int(depth<length))
    for events,h,p,k,q,dates,d in (
        ([(0,1),(1,-1)],2,1,3,1,[2,5],2),
        ([(4,1),(5,1)],2,1,3,-1,[6,9],2),
        ([(0,1),(1,-1)],3,1,4,1,[2,5,6],2)):
        a,b = family(events,h,p),family(events,k,q)
        require(fixed(a,b,dates)==len(dates) and shortest(events,h,p,k,q,dates)==dates
                and adaptive(a,b,dates)==d,"specific instance")
    print("complete-word comparisons",dict(checked),flush=True)


if __name__=="__main__":
    proofs()
    signs()
    examples()
