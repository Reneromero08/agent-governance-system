"""Post-grade only. Construct proposed tests before joining the sealed truth.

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
import sys
from collections import Counter,defaultdict
from math import gcd
from source58 import HERE,require,fetch,seal,pin,inspect,WINDOW
from run58 import FIRST,LONG,worlds,restore,READER
from audit58 import HARD,GUARD,LAST,TARGET
from eighteenth58 import load
from divisors54 import truth
from graph58 import generate,phase
from scalar58 import oracle


def propose(entry,signs):
    note = entry["notes"]["active"]
    trials = []
    for time,h,p,score,n,cut in note["promoted"]:
        prefix = signs[cut:n]
        require(oracle(prefix,h,p)[0]==score and prefix[-1][0]<time and
                (n==len(signs) or signs[n][0]>=time),"prefix")
        options = generate(prefix,h,p,range(time,GUARD))
        remaining = LAST-sum(t<min(time,GUARD) for t,*_ in note["witness"])
        tests = [(s,k,q,path) for s,k,q,path in options if path and len(path)<=remaining]
        trials.append((time,h,p,cut,n,options,tests,remaining))
    return trials


def examine(mode):
    *_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results58")
    require(tags==grade["sources"] and key==READER,"bindings")
    totals = Counter()
    groups = defaultdict(Counter)
    examples = []
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+i*10))
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            trials = propose(entry,signs)
            for *pre,options,tests,remaining in trials:
                totals.update(nominations=1,options=len(options),tests=len(tests),can=int(bool(tests)))
            if name not in HARD:
                continue
            # No true period, future sign, forecast outcome or grade
            # enters the generation or priority order above.
            seq = schedules[name][LONG-WINDOW:]
            k,q = truth(seq)
            pred = entry["rows"]["active"][0]
            outcome = "abstain" if not pred else "right" if all(
                pred[1][t%len(pred[1])]*pred[0]**(t//len(pred[1])%2)==2*seq[WINDOW+t-1]-1
                for t in range(1,129)) else "wrong"
            rows = groups[outcome]
            rows["total"] += 1
            if not trials or not entry["notes"]["active"]["live"]:
                continue
            time,h,p,cut,n,options,tests,remaining = trials[-1]
            rows.update(live=1,other=len(options),can=int(bool(tests)),available=len(tests))
            if (h,p)==(k,q):
                rows["exact_width"] += 1
                continue
            g = gcd(k,h)
            hits = [v for v in options if v[1:3]==(k,q)]
            require(len(hits)<=1,"duplicate")
            rows.update(proper=int(k%h!=0 and h%k!=0),common=int(g>=57),
                        compatible=int(bool(phase(h,p,k,q))),found=int(bool(hits)))
            if not hits:
                continue
            (s,_,_,path), = hits
            pos = 1+next((j for j,z in enumerate(tests) if z[1:3]==(k,q)),-1)
            same = oracle(signs[cut:],h,p,TARGET)[1]
            other = oracle(signs[cut:],k,q,TARGET)[1]
            conflict = sum(x*y<0 for x,y in zip(same,other,strict=True))
            gap = 0 if path is None else len(path)
            rows.update(supported=int(s>=level),path=int(bool(path)),one=int(gap==1),two=int(gap==2),
                        longer=int(gap>2),feasible=int(pos>0),first=int(pos==1),first3=int(0<pos<=3),
                        conflict=int(conflict>0),clashes=conflict,
                        final_score_better=int(oracle(signs[cut:],k,q)[0]>oracle(signs[cut:],h,p)[0]))
            if path:
                # The fixed test with fully revealed signs from the actual
                # rival must refute the wrong law, whatever its free bits.
                more = [(t,2*seq[t]-1) for t in path]
                both = signs[cut:n]+more
                require(oracle(both,h,p) is None and oracle(both,k,q),"bad test")
            if outcome=="wrong":
                examples.append([i,name,time,h,p,k,q,g,s,path,remaining,pos,len(tests),conflict])
    for name,c in groups.items():
        print(name,dict(c),flush=True)
    print("design",dict(totals),"examples",examples[:3],flush=True)
    seal("sibling58",dict(results=ref,code=[pin(HERE/f) for f in
        ("sibling58.py","graph58.py","audit58.py","scalar58.py")],
        groups=groups,totals=totals,examples=examples),mode)


if __name__=="__main__":
    examine(sys.argv[1])
