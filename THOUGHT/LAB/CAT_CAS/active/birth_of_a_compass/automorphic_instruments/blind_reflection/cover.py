"""All fixed mask sets, every adaptive reply-scale pair and fixed replay controls.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error reader.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the reflection law with no trusted list of clean masks
OFF-FRAME: integer scale ceiling, scalar completion, local independence outside the scale
"""
from itertools import combinations
from collections import Counter
import sys
from reader import abstract,MASKS,B,LAWS
from observe import read,save,need


def analyze():
    # Enumerate exactly the sets of available primes that divide each possible D.
    cover={frozenset(q for q in MASKS if not d%q) for d in range(1,B+1)}
    bad={x|y for x in cover for y in cover}
    results=abstract()
    for n in range(1,8):
        fixed=[ps for ps in combinations(MASKS,n) if not any(set(ps)<=m for m in bad)]
        need(len(fixed)==results[str(n)]["count"],"fixed")
        if fixed:
            need(fixed[0]==MASKS[1:] or fixed[0]==MASKS,"fixed list")
    # The two replies are either p-free D labels, or zero meaning no return.
    def live(p):
        factors=sum(1<<d for d in range(p,B+1,p))
        return [factors|(1<<r if r else 0) for r in range(B+1)]
    third={q:sum(1<<d for d in range(q,B+1,q)) for q in (3,5,7,11)}
    policy=Counter()
    for left in live(17):
        for right in live(13):
            survivors=left&right
            need(survivors&(1<<221) and survivors&(1<<442),"common blind spots")
            p=next(q for q,m in third.items() if not survivors&m)
            policy[p]+=1
    need(sum(policy.values())==513**2,"all replies")
    # Retrospective only. No additional signals or new assessment data.
    laws=read("transcript")["laws"]
    def resolves(z,ps):
        a=[(p,v) for p,v,n in z["history"] if p in ps and v is not None]
        candidates=[(k,d) for k,d in LAWS if all(d%p==0 or [k,d]==v for p,v in a)]
        return len(candidates)==1 and list(candidates[0])==z["law"]
    scores=[]
    for n in range(1,6):
        hits=[(sum(resolves(z,ps) for z in laws),list(ps)) for ps in combinations(MASKS[:5],n)]
        scores.append(dict(best=max(x[0] for x in hits),ties=[p for x,p in hits if x==max(h[0] for h in hits)]))
    return dict(fixed=results,adaptive=list(map(list,sorted(policy.items()))),panel=scores)


if __name__=="__main__":
    check=sys.argv[1:]==["--check"]
    need(check or not sys.argv[1:],"args")
    result=analyze()
    save("coverage",result,check)
    print(result)
