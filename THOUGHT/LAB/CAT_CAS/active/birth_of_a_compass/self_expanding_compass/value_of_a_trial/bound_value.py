"""Recount independent partitions, votes, histories and the exact row threshold after scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations,product
import json
import sys

from trial_worlds import BASE,installation

LEARNING = "20810288f167bd2cdb8392f1699559f93cbab5b0dfc47477d5bf0c1c6bd90b00"
TESTING = "ac4430ebd145f3360333616ce76700a0f37f66caabcec1e52abedf04b82f0ba9"
VERDICT = "14d4c0c6d26ad0f3b49423d0f2843ab3c7d8b43b56f4ab55257f08483de0ae2a"
WORDS = list(product((-1,0,1),(-1,0,1),(-1,0,1),(-1,0,1,2)))


def require(ok):
    if not ok:
        raise ValueError("Independent check failed")


def read(name,pin):
    raw = (BASE/name).read_bytes()
    require(sha256(raw).hexdigest()==pin)
    body = json.loads(raw)
    return body["geometry"]["coordinates"]["data"] if name.endswith("holo") else body


def counts(w):
    # Derive the separation counts directly from bucket sizes. The
    # actual naming of each of the two observations is immaterial.
    columns = [tuple(int(x==c[0]) for x in c) for c in w.decks]
    labels = list(zip(*w.roles))
    n = len(w.roles)
    def pairs(ids):
        return sum(x*(x-1)//2 for x in Counter(ids).values())
    base = (n*(n-1)//2,pairs(labels[0]),pairs(w.roles))
    def delta(row):
        left = pairs(row),pairs(zip(row,labels[0])),pairs(zip(row,w.roles))
        return tuple(a-b for a,b in zip(base,left))
    single = [delta(row) for row in columns]
    double = [delta(list(zip(c,d))) for c,d in combinations(columns,2)]
    return base,single,double


def old_expressions(learning):
    saved = json.loads(learning["parent"])["geometry"]["coordinates"]["data"]["family"]
    out = {}
    for i,(j,k,rev) in enumerate(saved):
        if learning["archive"]["first"]>>i&1:
            a,b,c,p = WORDS[j]
            out[i] = a,b,c,k*(1<<(p+1))
            require(b==1 and a>=0 and out[i][3]<=47 and rev==0)
    require(len(out)==57 and (0,1,-1,47) in out.values())
    return out


def decisions(evidence,old,extra):
    base,single,double = evidence
    def best(groups,a,b,c):
        return max(a*x+b*y+c*z for x,y,z in groups)
    old_votes = {i:32*best(double,x,y,z)>k*best(single,x,y,z)
                 for i,(x,y,z,k) in old.items()}
    def term(expr):
        kind,coefficients = expr
        return best({"unsplit":[base],"single":single,"pair":double}[kind],*coefficients)
    other = {}
    for i,(lhs,rel,rhs,r) in enumerate(extra):
        x,y = term(lhs),term(rhs)
        other[i] = bool({"=":x==y,"<":x<y,">":x>y}[rel]^r)
    return old_votes,other


def theorem_check():
    from challenge import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
    raw = (BASE/"Bound.lean").read_bytes()
    pin = "7119a9c267eb2cc9f77ed6e7d15d6cbacec2972d47ec46bc2357c4fd0eaee5e3"
    require(sha256(raw).hexdigest()==pin)
    source = raw.decode()
    skeleton,key = extract_locked_skeleton(source)
    require(skeleton.count("PROOF_SLOT:")==2 and verify_repair_preserves_lock(skeleton,source)[0])
    v = certify_lean_source(source,original_locked_source=skeleton)
    reports = ["'Limit."+name+"' depends on axioms: [propext, Classical.choice, Quot.sound]"
               for name in ("limiting_vote","missed")]
    require(v.passed and v.status=="lean_kernel_verified" and v.certificate_sha256==pin and
            v.lock_sha256==key and v.compiler_output.splitlines()==reports)
    return dict(proof=pin,lock=key,status=v.status,reports=reports)


def audit():
    learning,testing = read("learning.holo",LEARNING),read("testing.holo",TESTING)
    verdict = read("assessment.json",VERDICT)
    old = old_expressions(learning)
    extra = learning["expressions"]
    summary = [Counter() for _ in range(3)]
    for j,case in enumerate(testing["rows"]):
        level = j//64
        seed,n = case["seed"],case["n"]
        record = verdict["groups"][level][j%64]
        require(seed==record["seed"] and n==(8<<level))
        live = [set(old),set(range(len(extra)))]
        for t,block in enumerate(case["steps"]):
            position = block["picks"]["learned"]
            probe = installation(seed+8*t+position,n)
            won = block["evidence"][str(position)]["won"]
            answers = decisions(counts(probe),old,extra)
            if any(won):
                for scope,votes in zip(live,answers,strict=True):
                    scope.intersection_update({i for i,b in votes.items() if won[int(b)]})
            actual = [sum(1<<i for i in s) for s in live]
            require(actual==[int(x,16) for x in block["after"]["learned"]["bits"]])
        stats = summary[level]
        switched = not live[0]
        stats["changed"] += int(switched)
        for ix,kind in enumerate(("context","row","mixed","paired")):
            w = installation(seed+40+ix,n,kind,4)
            info = counts(w)
            answers = decisions(info,old,extra)
            votes = {int(answers[switched][i]) for i in live[switched]}
            recommendation = next(iter(votes)) if len(votes)==1 else -1
            require(recommendation==case["choices"]["learned"][ix])
            won = record["releases"][ix]["won"]
            if recommendation==-1:
                result = "defer"
            elif won[recommendation]:
                result = "success"
            else:
                result = "failed"
            stats[("changed_" if switched else "unchanged_")+result] += 1
            stats[kind+"_"+result] += 1
            if kind=="row":
                r = 4
                _,single,double = info
                changes = max(c for a,b,c in single)
                q,rem = divmod(changes,2*(r-1))
                require(not rem and 1<=q<=n)
                u,d = n*r*r,q*(r-1)
                require(max(b-c for a,b,c in single)==4*u and
                        max(b-c for a,b,c in double)==6*u-2*d)
                fooled = all(answers[0].values())
                require(fooled==(16*d<u) and won==[1,0])
                stats["all_57_wrong"] += int(fooled)
                stats["worst_unanimity_"+result] += int(fooled)
    return dict(source=[LEARNING,TESTING,VERDICT],proof=theorem_check(),levels=summary)


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]))
    report = audit()
    print(report["levels"])
    raw = json.dumps(report,sort_keys=True,indent=2)+"\n"
    path = BASE/"bound.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("x") as out:
            out.write(raw)
    require(path.read_text()==raw)
