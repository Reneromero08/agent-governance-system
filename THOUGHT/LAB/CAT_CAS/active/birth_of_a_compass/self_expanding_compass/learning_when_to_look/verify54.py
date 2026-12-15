"""Independent signed-word search and verification of elimination, anchors and calendars.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from random import Random
from source54 import HERE,require,fetch,checksum,anonymous
from direct54 import controls,reference
from family54 import Buyer
from lags54 import Lags
from run54 import SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "bd20945a01ae4f6e580976660faf39d37b231aaf47895eabbed0d5a02a4ba669"


def lean():
    src = (HERE/"Survivors.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("Bool.xor","Bool.and"),("r s = some b","r s = none"),
                ("a.cell s = a.cell t","a.cell s = a.cell s"),("= v","= true")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Survivors54.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    controls()
    targets = tuple(range(11,16))
    tested = 0
    for d,p in product(range(1,5),(1,-1)):
        for signs in product((0,1,-1),repeat=5):
            events = [(t,x) for t,x in zip((0,1,3,5,7),signs,strict=True) if x]
            ref = reference(d,p,(2,3),events,targets)
            subject = Buyer(d,p,(2,3),Counter(),11,5)
            for t,x in events:
                subject.add(t,x)
            require(subject.alive==sum(1<<i for i in ref),"wrong survivors")
            if ref:
                for j,t in enumerate(targets):
                    actual = subject.minus(t)
                    for i,values in ref.items():
                        observed = 0 if actual is None else 1-2*((actual>>i)&1)
                        require(observed==values[j],"wrong conditional")
            words = set(ref.values())
            forced = list(next(iter(words))) if len(words)==1 and 0 not in next(iter(words)) else None
            require(subject.forecast()==forced,"union")
            tested += 1
    print("direct conditional tests",tested,flush=True)


def lags():
    rng = Random(540952)
    total = 0
    for level in (1,3,13):
        sample = {t:rng.choice((-1,1)) for t in sorted(rng.sample(range(1300),480))}
        f = Lags(level,Counter())
        previous = {}
        for t,x in sample.items():
            f.add(t,x)
            previous[t] = x
            if len(previous)%40==0:
                direct = Counter((j,y*previous[u-j]) for u,y in previous.items()
                                 for j in range(57,min(u,639)+1) if u-j in previous)
                require(list(f.nominations())==[(d,p) for d in range(57,640) for p in (1,-1)
                         if direct[d,p]>=level],"lag carry")
                total += 2*583
    print("lag comparisons",total,flush=True)


def replay():
    from verify53 import reference as minimum
    obj,ref = fetch("school54")
    histories,bill = anonymous()
    study = obj["study"]
    require(ref==SCHOOL and obj["bill"]==bill and checksum(histories)==obj["histories"],"source")
    recovered = []
    for i,events in enumerate(histories):
        _,r = minimum(events)
        if not r:
            continue
        exact,(m,b,p,q),d,gain = r
        if b!=1 or p**m!=q:
            continue
        vote = Counter()
        for t,x in events:
            vote[t%d] += x*p**(t//d%2)
        flips = {t%(m*d) for t,x in events if (x*p**(t//d%2)<0)!=(vote[t%d]<0)}
        recovered.append([i,d,p,m,len(flips),gain])
    require(recovered==study["certificates"],"sparse teacher drift")
    peak = Counter(k for i,d,p,m,k,gain in recovered).most_common(1)[0][0]
    require(peak==study["peak"],"structure")
    counts = Counter(m for i,d,p,m,k,gain in recovered)
    ms = [m for m in sorted(counts) if counts[m]>study["pooled_floor"]]
    require(ms==study["multiples"],"support")
    # Independent loop over actual accessible dates, rather than floor arithmetic.
    rate = [1<<32]
    n = bill["old_purchases"]-bill["rows"]
    for _ in range(100):
        rate.append(rate[-1]*(n-bill["signs"])//n)
    for scale,key in enumerate(("clean","ordinary","extended")):
        choice,rows = study["grid"][key]
        for value,start in rows:
            actual = 0
            for i,d,p,m,k,gain in recovered:
                if m not in ms or k!=peak or start<m*d*scale:
                    continue
                for a in ms:
                    if a*d>639:
                        continue
                    for t in range(4096,4224):
                        visits = sum(u<4063 for u in range(t-d*a,start+d-1,-d*a))
                        actual += rate[0]-rate[visits]
            require(value==actual,"opportunity")
        require(max(rows)[1]==choice,"optimum")
    print("teacher histories",len(histories),"compressions",len(recovered),"grid checks",51,
          "cost",sum(study["work"].values())+bill["projection"],flush=True)


if __name__=="__main__":
    lean()
    small()
    lags()
    replay()
