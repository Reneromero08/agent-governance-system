"""Compute which detector comparisons would distinguish an additive rule from a quotient of it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from collections import Counter,defaultdict
from itertools import combinations
import json
from math import comb,gcd,isqrt
from random import Random
import subprocess

from inputs import HERE,HYPOTHESES,CALIBRATION,check
from intervene import package,save
from remember_relation import decode,digest,ident,open_record,reopen

COMPARISON = "440aaa13e442a87d0f7433d2acde341285992e22cb3bbb813be68fc07755806f"
PLAN = "compass.additive_challenges.v1"


def port(key,patterns=None):
    msg = dict(request="bank",key=key)
    if patterns is not None:
        check(tuple(key)==CALIBRATION,"Transfer feedback prohibited")
        msg.update(request="equivalent",patterns=patterns)
    result = subprocess.run(["python3","-B",str(HERE/"instrument.py")],
                            input=json.dumps(msg),capture_output=True,text=True)
    check(result.returncode==0,"Detector error "+result.stderr[-380:])
    return json.loads(result.stdout)


def sparse(key):
    size,bank = port(key)
    check(all(len(col)==len(set(col)) and all(0<=k<size for k in col) for col in bank),
          "Bad singleton response")
    return size,[{j:1 for j in col} for col in bank]


def extension(index):
    # Transfer an ordered additive summary only. Each primitive now
    # exposes its coordinate action experimentally. On the earlier task
    # those actions are exactly the contributions of the marked records.
    weights,region,combine = HYPOTHESES[index]
    check(region=="all" and combine=="ordered" and weights[0]*weights[1]!=0,
          "No invariant lift to arbitrary signed coordinate effects")
    return dict(terms=list(weights),region=region,combine=combine)


def delta(bank,a,b=()):
    total = Counter()
    for j in a:
        total.update(bank[j])
    for j in b:
        total.subtract(bank[j])
    return gcd(*total.values())


def divisors(d):
    check(d>0,"No nonzero discrepancy")
    possible = {k for i in range(1,isqrt(d)+1) if d%i==0 for k in (i,d//i) if k>1}
    return possible


def response(g,period):
    return g==0 or bool(period and g%period==0)


def sparse_queries(bank):
    # Include every nonempty support of at most three records vs
    # the empty one. To give a nonunit gcd after a third binary
    # column, every count-one coordinate must occur in that column.
    inverted = defaultdict(set)
    for i,col in enumerate(bank):
        for k in col:
            inverted[k].add(i)
    counts = Counter()
    choices = {}
    checks = 0
    binary = all(all(t==1 for t in col.values()) for col in bank)
    def see(a):
        nonlocal checks
        z = delta(bank,a)
        counts[z] += 1
        checks += 1
        if z not in choices:
            choices[z] = a
    for i in range(len(bank)):
        see((i,))
    for i,j in combinations(range(len(bank)),2):
        see((i,j))
    for i,j in combinations(range(len(bank)),2):
        single = bank[i].keys()^bank[j].keys()
        rest = range(j+1,len(bank))
        if binary and single:
            pool = min((inverted[x] for x in single),key=len)
            rest = sorted(k for k in pool if k>j and single.issubset(bank[k]))
            counts[1] += len(bank)-j-1-len(rest)
        for k in rest:
            see((i,j,k))
    total = sum(comb(len(bank),i) for i in (1,2,3))
    check(total==sum(counts.values()),"Missed comparisons")
    return choices,dict(counts=sorted(counts.items()),computed=checks,total=total)


def plan(bank):
    choices,cost = sparse_queries(bank)
    # 0 stands for exact addition and any longer periods that
    # cannot yet be distinguished from exact addition.
    candidates = {0}
    for g in choices:
        if g:
            candidates.update(divisors(g))
    def generate(live,remaining):
        crossing = []
        for g,a in choices.items():
            yes = {k for k in live if response(g,k)}
            gain = min(len(yes),len(live)-len(yes))
            if gain:
                crossing.append((-gain,len(a),a,g,yes))
        if not crossing or remaining==0:
            return dict(live=sorted(live))
        _,_,a,g,yes = min(crossing)
        return dict(live=sorted(live),pattern=a,delta=g,
                    same=generate(yes,remaining-1),different=generate(live-yes,remaining-1))
    rng = Random(553872)
    draws = []
    sizes = [comb(len(bank),i) for i in (1,2,3)]
    for _ in range(8):
        size = rng.choices([1,2,3],weights=sizes)[0]
        draws.append(sorted(rng.sample(range(len(bank)),size)))
    return dict(space=cost,tree=generate(candidates,8),random=draws)


def main(mode):
    check(mode in ("check","record"),"Bad mode")
    h,p = decode(reopen(COMPARISON))
    check(p==0,"Learned period too early")
    size,bank = sparse(CALIBRATION)
    body = dict(sensor=extension(h),weights=COMPARISON,width=size,bank=ident(
                [sorted(col) for col in bank]),records=len(bank),policy=plan(bank),
                sources={f:digest((HERE/f).read_bytes()) for f in ("instrument.py","observe.py")})
    print(body["policy"],flush=True)
    raw = package(PLAN,body,"freeze_anonymous_comparisons")
    check(ident(open_record(raw,digest(raw),PLAN))==ident(body),"Changed decision tree")
    save("questions.holo",raw,mode=="record")


if __name__=="__main__":
    import sys
    main(*sys.argv[1:])
