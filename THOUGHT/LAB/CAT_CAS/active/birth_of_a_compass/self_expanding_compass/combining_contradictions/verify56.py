"""Check local costs against full worlds and learned support against an exhaustive base scan.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from random import Random
from source56 import HERE,require,fetch,checksum,anonymous
from scalar56 import worlds,controls
from union56 import expand
from cost56 import replay
from math import comb
from induct53 import packed,costs
from run56 import SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "b8ad80b0184cf7a386136739ca6f71857c637fef13f41013e1cbd7c69c9bd133"


def lean():
    src = (HERE/"Edits.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("min r.pos r.neg","max r.pos r.neg"),("r.neg + n","r.pos + n"),
                ("a = b","a < b"),("least rs","least []")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Edits56.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    fixture = controls()
    rows = [fixture[::1],[(t,x) for t,x in fixture if not t%57],[(t,x) for t,x in fixture if t%57]]
    def amount(seq,m):
        r = replay(seq,57,1,m,Counter())
        return r.price if r else None
    require(amount(rows[1],3)==amount(rows[2],2)==1 and amount(fixture,2) is None
            and amount(fixture,3) is None and all(amount(fixture,m)==3 for m in range(4,12)),
            "mixing periods")
    total = n = probes = 0
    for d,p in product((1,2),(1,-1)):
        for k in range(4):
            spec = [(2,min(1,k)),(3,k)]
            for signs in product((0,-1,1),repeat=5):
                obs = [(t,x) for t,x in zip((0,1,2,4,7),signs,strict=True) if x]
                targets = list(range(4096,4102))
                out = worlds(d,p,spec,obs,targets)
                r = expand(obs,d,p,spec,Counter())
                require(bool(out)==bool(r.alive),"consistency")
                total += 1
                n += sum(out.values())
                if not out:
                    continue
                for i,t in enumerate(targets):
                    answers = {word[i] for word in out}
                    require(r.value(t)==(next(iter(answers)) if len(answers)==1 else 0),"votes")
                    probes += 1
                r.stop = r.start+len(targets)
                require(r.forecast()==(list(next(iter(out))) if len(out)==1 else None),"release")
    print("exact cases",total,"worlds",n,"votes",probes,flush=True)


def price(events,d,p,m):
    # Direct assignment of all occupied slots, then try both possible
    # base signs in each residue. Return an impossibility explicitly.
    rows = {}
    for t,x in events:
        j = t%d
        a = rows.setdefault(j,{})
        value = x*p**((t//d)%2)
        slot = t%(m*d)
        if a.setdefault(slot,value)!=value:
            return None
    return sum(min(sum(y!=s for y in a.values()) for s in (-1,1)) for a in rows.values()),rows


def exhaustive(events,level):
    best = None
    data = packed(events)
    work = Counter()
    stats = [None]+[costs(data,d,work) for d in range(1,640)]
    if any(not count for d in range(1,57) for s,count in stats[d][1]):
        return None
    for d in range(57,640):
        n,pairs = stats[d]
        if n+1>len(events)-level or (best and n+1>best[0]):
            continue
        for p,mixed in pairs:
            for m in range(1,639//d+1):
                if dict(stats[m*d][1])[p**m]:
                    continue
                if not mixed and m!=1:
                    continue
                k,cells = price(events,d,p,m)
                require(len(cells)==n,"occupancy")
                score = 1 if not k else (3+2*(k+1).bit_length()+(comb(m*d,k)-1).bit_length())
                spec = (score+n,k,d,m,-p,n,sum(map(len,cells.values())))
                if score+n<=len(events)-level and (not best or spec<best):
                    best = spec
    if best:
        total,k,d,m,p,n,count = best
        return [d,-p,m,k,n,count,len(events)-total]


def school():
    obj,ref = fetch("school56")
    histories,grammar,bill = anonymous()
    ms,level = grammar
    require(ref==SCHOOL and obj["bill"]==bill and checksum(histories)==obj["histories"],"receipts")
    data = obj["study"]
    rng = Random(561462)
    certs = []
    votes = [Counter(),Counter()]
    for i,events in enumerate(histories):
        y = [x for t,x in events]
        rng.shuffle(y)
        for k,seq in enumerate((events,[(t,x) for (t,_),x in zip(events,y,strict=True)])):
            rule = exhaustive(seq,level)
            if not rule:
                continue
            d,p,m,n,*_ = rule
            votes[k][m,n] += 1
            if k==0:
                certs.append([i,*rule])
                transformed = [(t,x*(-1 if (t%d)%3 else 1)) for t,x in events]
                require(price(transformed,d,p,m)[0]==n,"residue symmetry")
    require(certs==data["certificates"],"full enumeration")
    for k,name in enumerate(("votes","null")):
        require(votes[k]=={tuple(pair):v for pair,v in data[name]},"votes")
    floor = max(1,max(votes[1].values(),default=0))
    caps = {m:1 for m in ms}
    for (m,n),v in votes[0].items():
        if v>floor and n:
            caps[m] = max(caps.get(m,0),n)
    require([m*16+caps[m] for m in sorted(caps)]==data["program"],"induction")
    print("independent width scan",2*len(histories),"certificates",len(certs),"limits",caps,flush=True)


if __name__=="__main__":
    lean()
    small()
    school()
