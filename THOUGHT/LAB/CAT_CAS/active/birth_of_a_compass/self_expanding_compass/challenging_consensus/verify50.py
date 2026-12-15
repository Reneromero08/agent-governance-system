"""Independently verify the pair generator, archive projection and completion counts.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product
from collections import Counter
from random import Random
from blind50 import HERE,require,fetch,pin,lineage,project_history,LIMIT,HISTORY,PREV
from distances50 import Spacings,counts,propose,supported
from fit50 import LIMIT_PAID,sources
from run50 import READER,SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "ab9d003c540db342ee402061fb3df795289a398064f091d84aea67fb3a30c924"


def certify():
    src = (HERE/"Horizon.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==5,"changed problem")
    for a,b in (("\u2264 56","\u2264 57"),("outsider 225","outsider 224"),
                ("t < 112","t < 111"),("2*d","3*d")):
        mutant = src.replace(a,b)
        require(src!=mutant and not verify_repair_preserves_lock(skeleton,mutant)[0],"lock mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Horizon50.")==5
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def scalar(events,d,p):
    slots = {}
    for t,x in events:
        if not x:
            continue
        y = x if p==1 or t%(2*d)<d else -x
        if slots.setdefault(t%d,y)!=y:
            return None
    return slots


def brute():
    cases = 0
    for d in range(1,6):
        for p in (1,-1):
            for v in product((0,1,-1),repeat=5):
                series = list(zip((-7,-1,0,2,9),v,strict=True))
                for test in ([(1,1),(4,-1)],[(0,1),(0,-1)],[]):
                    base = both = 0
                    for c in product((-1,1),repeat=d):
                        def ok(sequence):
                            return all(not x or c[t%d]*p**(t//d%2)==x for t,x in sequence)
                        if ok(series):
                            base += 1
                            both += int(ok(test))
                    require(counts(d,p,series,test)==(base,both),"assignment disagreement")
                    cases += 1
    require(counts(5,-1,[(-1,1),(2,0),(3,-1),(8,1),(-6,-1)],
                   [(0,1),(5,-1),(0,1)])==(8,4),"blank and negative origin")
    require(counts(10**6,-1,[(10**6-1,-1),(-1,1)],[(0,1)])==(1<<999999,1<<999998),"large")
    print("assignment tests",cases,flush=True)


def candidates(events,lo,hi):
    directions = Counter()
    for i,(t,x) in enumerate(events):
        for u,y in events[:i]:
            if lo<t-u<=hi:
                directions[t-u,x*y] += 1
    output = {}
    for (d,p),support in directions.items():
        s = scalar(events,d,p)
        if s is not None:
            output[d,p] = (len(events)-len(s),support)
    return output


def exhaustive():
    ncases = 0
    for row in product((0,-1,1),repeat=8):
        events = [(t,x) for t,x in enumerate(row,-5) if x]
        work = Counter()
        scan = Spacings(1,7)
        for t,x in events:
            scan.add(t,x,work)
        truth = candidates(events,1,7)
        require(set(propose(events,1,7,work))=={(k,-d,p) for (d,p),(k,v) in truth.items()},"lags")
        for k in range(1,8):
            best = max(((h,-d,p) for (d,p),(h,z) in truth.items() if z>=k),default=None)
            require(scan.emerge(events,k,work)==best,"bit counter")
            ncases += 1
    print("lag threshold tests",ncases,flush=True)


def peak(events,low,high):
    best = 0
    hits = Counter()
    for i,(t,x) in enumerate(events):
        for u,y in events[:i]:
            d,p = t-u,x*y
            if low<d<=high:
                hits[d,p] += 1
                if hits[d,p]>best and scalar(events[:i+1],d,p) is not None:
                    best = hits[d,p]
    return best


def calibration():
    school,tag = fetch("school50")
    reader,ref = fetch("reader50")
    require(ref==READER and reader["lesson"]==tag==SCHOOL and
            reader["source"]==school["source"]==PREV and school["history"]==HISTORY
            and reader["files"]==school["files"]==sources()
            and reader["writer_code"]==pin(HERE/"eleventh50.py"),"provenance")
    feature,learner,_,params = lineage()
    records,bill = project_history(feature,learner,params)
    require(bill==school["bill"],"archive")
    broken = []
    for stream in records:
        events = [(t,x) for t,x in stream if x]
        ok = any(scalar(events,d,p) is not None for d in range(1,LIMIT+1) for p in (1,-1))
        require(supported(events,LIMIT,Counter())==ok,"wrong eligibility")
        if not ok:
            broken.append(events)
    rng = Random(5099)
    study = school["study"]
    require(len(broken)==study["contradictions"],"broken logs")
    maxima = []
    for rep in range(5):
        high = 0
        top = Counter()
        for seq in broken:
            ys = [x for t,x in seq]
            if rep:
                rng.shuffle(ys)
            current = [(t,x) for (t,_),x in zip(seq,ys,strict=True)]
            if rep:
                high = max(high,peak(current,LIMIT,LIMIT_PAID-1))
            rank = candidates(current,LIMIT,LIMIT_PAID-1)
            if rank:
                _,neg_d,p = max((h,-d,p) for (d,p),(h,z) in rank.items())
                top[-neg_d,p] += 1
        if rep:
            maxima.append([high,max(top.values())])
        else:
            require(study["top"]==[[d,p,n] for (d,p),n in top.most_common(10)],"voting")
    require(maxima==study["nulls"] and 1+max(k for k,_ in maxima)==study["message"][0],"floor")
    print("historical",len(records),len(broken),study["top"][:3],"counterfeits",maxima,flush=True)


if __name__=="__main__":
    certify()
    brute()
    exhaustive()
    calibration()
