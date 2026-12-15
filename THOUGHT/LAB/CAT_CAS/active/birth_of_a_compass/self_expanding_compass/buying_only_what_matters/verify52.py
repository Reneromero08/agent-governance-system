"""Independently check the teacher and all per-history withdrawals after calibration.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from lesson52 import HERE,require,fetch,sources,anonymous,LIMIT_PAID
from family52 import certify,decode
from oracle52 import reference
from induct52 import select
from twins52 import make_pair,extrema
from run52 import READER,SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "3781ac2dc8435f6742e24e920a9355f59a6ea75cb29f19702b22df1d03747783"


def lean():
    src = (HERE/"Teacher.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(ref==LOCK and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("c.width","1"),("fits r c y","fits r c x"),("Bool.xor","Bool.and"),
                ("= some b","= none")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement changed")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Teacher52.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    n = 0
    for d in range(1,6):
        options = []
        for w in range(1,d+1):
            for v in product((1,-1),repeat=w+1):
                options.append([v[t%w]*v[-1]**(t//w%2) for t in (0,1,4,7,14,23)])
        for vals in product((0,1,-1),repeat=6):
            seq = [[t,16,0,0,x] for t,x in zip((0,1,4,7,14,23),vals,strict=True)]
            matching = [y for y in options if all(not x or x==z for x,z in zip(vals,y,strict=True))]
            truth = {}
            for i,(t,a,s,f,x) in enumerate(seq):
                choices = {v[i] for v in matching}
                if not x and len(choices)==1:
                    truth[t] = choices.pop()
            require(certify(seq,d,Counter())==reference(seq,d)[0]==truth,"teacher")
            n += 1
    for d in range(57,113):
        a,b,k = make_pair(d,4211+d)
        require(len(b)==2*len(a) and d<=k<2*d and
                [j for j in range(2*d) if a[j%d]!=b[j]]==[k] and
                all(a[t%d]==b[t%(2*d)] for t in range(4063,4095)) and
                any(a[t%d]!=b[t%(2*d)] for t in range(4096,4224)),"twins")
    require(extrema([],lambda x:(1,))==((1,),()),"constant")
    require(extrema([0,1],lambda x:(x[0],-x[1],-x[0]))==(None,(0,2)),"repeats")
    stream = iter(((1,),(-1,1)))
    try:
        extrema([0],lambda x:next(stream))
    except ValueError:
        pass
    else:
        raise ValueError("width change")
    print("brute teaching cases",n,"near double widths",56,flush=True)


def audit():
    school,ref = fetch("school52")
    reader,tag = fetch("reader52")
    require(tag==READER and ref==reader["lesson"]==SCHOOL and
            reader["files"]==school["files"]==sources(),"archive changed")
    report = school["study"]
    seqs,bill = anonymous()
    require(school["bill"]==bill and len(seqs)==bill["distinct"],"projection")
    width = LIMIT_PAID-1
    pairs = {i:(score,fake) for i,score,fake in report["paired"]}
    require(report["gate"]==max(report["null"])+1 and
            report["joint"]==max(report["gate"],max(b for a,b in pairs.values())+1),"floor")
    votes = []
    all_votes = []
    seen = set()
    for i,seq in enumerate(seqs):
        truth,credit = reference(seq,width)
        require(certify(seq,width,Counter())==truth and
                certify(seq,width,Counter(),score=True)==credit,"independent scalar replay")
        current = [(i,a,s,f,truth[t]) for t,a,s,f,x in seq if t in truth]
        all_votes.extend(current)
        if truth and credit>=report["gate"]:
            require(pairs[i][0]==credit,"wrong certificate length")
            seen.add(i)
            if credit>=report["joint"]:
                votes.extend(current)
    rules,stats = select(votes)
    require(seen==set(pairs) and stats==report["passed"] and select(all_votes)[1]==report["all_rows"]
            and tuple(rules)==decode(report["program"]) and len(votes)==report["admitted_labels"],
            "training disagreement")
    dropped = {i for i,*_ in votes}
    changes = sum(select([r for r in votes if r[0]!=i])[0]!=rules for i in dropped)
    print("scalar agreement",len(seqs),"labels",len(votes),"rules",rules,"deletions at fixed floor",
          len(dropped),"changes",changes,"offline",sum(report["work"].values())+bill["projection"],flush=True)


if __name__=="__main__":
    lean()
    small()
    audit()
