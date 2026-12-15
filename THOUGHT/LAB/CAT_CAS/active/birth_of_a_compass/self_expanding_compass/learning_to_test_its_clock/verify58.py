"""Check the precommitted calendar, support detector and adaptive tests.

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
from collections import Counter
from itertools import product
from random import Random
from source58 import HERE,require,fetch
from run58 import SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from calendar58 import START,REGULAR,UNIFORM,dates
from scalar58 import oracle,explicit,momentary
from returns58 import search,Return
from buyer58 import plan_tests

LOCK = "a8bc063ebf99461295964a5394730720e650418a14248c57e3669fc2bdec0a3f"


def lean():
    src = (HERE/"Tests.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("hits xs + occupied","hits xs + hits"),("t % a :=","s % a :="),
                ("2*k","3*k"),("goal * goal","goal * k")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Tests58.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)



def small():
    n = total = forced = 0
    targets = range(4096,4224)
    for bits in product((-1,0,1),repeat=7):
        events = [(t,x) for t,x in zip((0,1,3,5,6,8,13),bits,strict=True) if x]
        for level in (1,2,3):
            found = search(events,Counter(),level,8)
            require(found==explicit(events,level,8),"mismatch")
            n += 1
            if not found:
                continue
            for spec in found:
                score,h,p = spec
                g,y = oracle(events,h,p,targets)
                a = Return(events,spec,Counter())
                require(score==g and a.output()==([1,[1,*y]] if all(y) else None),"projection")
                total += 1
                forced += sum(bool(v) for v in y)
    # A correctly signed return across missing steps. A bad pair outside
    # the target class still kills the law.
    good = [(0,1),(6,1),(9,-1)]
    bad = [(0,1),(1,1),(6,-1)]
    require(oracle(good,3,-1,[15])==(2,[-1]) and oracle(bad,3,-1,[4]) is None,"gap")
    require(oracle([(0,1),(1,1)],2,-1,[2,3])==(0,[-1,-1]),"orientation")
    print("search cases",n,"eligible",total,"forced signs",forced,flush=True)


def alarms():
    # If every maximal copy is observed, no smaller copy can add a free
    # target. Test that the agenda includes every required first opportunity.
    rng = Random(585798)
    n = 0
    for h in range(1,640):
        signs = [(u,1) for u in rng.sample(range(640,1410),200)]
        due = plan_tests(signs,h,1410,Counter(),True)
        for m in range(1,min(11,639//h)+1):
            w = h*m
            observed = {t%w for t,x in signs}
            for u in range(4096,4224):
                if u%w in observed:
                    continue
                key = 1410+(u-1410)%w
                require(any(a%w==0 for t,row in due.items() if (t-key)%w==0 for a in row),
                        "uncovered challenge")
                n += 1
        for t,row in due.items():
            for w in row:
                require(1410<=t<1410+w and (t-4096)%w<128 and
                        all((t-r)%w for r,x in signs),"incorrect appointment")
    print("free cells represented",n,flush=True)


def direct(seed):
    rng = Random(seed)
    return [{i for i in range(840) if rng.randrange(8)<k} for k in (4,5,6,7)]


def slots(mask):
    return {j for j in range(840) if j<72 or mask&(1<<((j-72)//24))}


def score(x,scenes,level):
    tests = []
    for j,observed in enumerate(scenes):
        seq = sorted(slots(x)&observed)
        tests.extend((momentary(h,seq),h,j) for h in range(57,640))
    weakest = min(tests)
    missing = sum(max(level-g,0) for g,h,j in tests)
    limit = sum(min(g,level*2) for g,h,j in tests)
    return [weakest[0],-missing,limit],list(weakest),sum(g>=level for g,h,j in tests)


def design():
    school,key = fetch("school58")
    require(key==SCHOOL,"lesson")
    level = school["level"]
    data = school["study"]
    scenes = direct(581419)
    memo = {}
    def candidate(k):
        if k not in memo:
            memo[k] = score(k,scenes,level)
        return memo[k]
    x = START
    for i,(mask,quality,worst,moves,tested) in enumerate(data["path"]):
        require(x==mask and candidate(x)[:2]==(quality,worst),"wrong champion")
        gaps = {j for j in range(32) if not x>>j&1}
        targets = slots(x)
        choices = []
        h = worst[1]
        for j in gaps:
            # All new dates generated by translating the old pilot by
            # one weakest return, projected back onto block addresses.
            if not any(72+j*24<=v<96+j*24 for t in targets for v in (t-h,t+h)):
                continue
            choices.extend(x+(1<<j)-(1<<k) for k in range(32) if k not in gaps)
        x = max([x,*sorted(choices)],key=lambda u:candidate(u)[0])
        require(moves==len(choices) and len(memo)==tested,"candidate count")
    require(x==mask==int.from_bytes(bytes(data["program"]),"little"),"not stable")
    require(list(dates(x))==sorted(i-72 for i in slots(x) if i>=72),"decoded dates")
    for k,v in (("chosen",x),("regular",REGULAR),("random",UNIFORM),("initial",START)):
        for seed,expected in enumerate(data["diagnostics"][k],582201):
            key,_,hits = score(v,direct(seed),level)
            require([*key,hits]==expected,"held out scenes")
    print("direct profiles",len(memo),"program",x,"erasures checked",64,flush=True)


if __name__=="__main__":
    lean()
    small()
    alarms()
    design()
