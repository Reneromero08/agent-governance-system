"""Score sealed choices, then audit every substitute and the rank-one prediction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify287.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose the next single-source falsification measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from collections import Counter
from itertools import combinations, permutations
from fractions import Fraction
from pathlib import Path
import json

from design282 import check, pin, save
from instrument287 import ACTIONS, Q, PAD, SPLITS, archive, context, query, verify
from verify280 import PR, coefficient, panel

SEAL = "ebe4d33e695c5ef35c25f48d80ac57ab1fa3bdc029c59492935f792233b107b3"
PLAN = Path(__file__).resolve().parents[5]/"_research/gates/primon-invariant/001.plan.json"
DEN = 2*Q*Q
ALL = range(6)


def independent(source, pair, k):
    """Second implementation over rationals. Also predict D from unmixed means."""
    i,j = ACTIONS[k]
    p,q = PR[i],PR[j]
    def raw(z):
        return [coefficient(z,source[s][1]) for s in pair]
    def mixture(z):
        a,b = raw(z)
        pad = Fraction(PAD,Q)
        return ((99*a[0]+b[0])/100-pad, (99*a[1]+b[1])/100+pad)
    def difference(z):
        a,b = raw(z)
        return (a[0]-b[1],a[1]-b[0])
    def products(x,y):
        v = [a*b for a in x for b in y]
        if p==q and x[0]<=0<=x[1]:
            v.append(0)
        return min(v),max(v)
    mu = products(mixture(p),mixture(q))
    plus,minus = mixture(p*q),mixture(p*q.conjugate())
    d = tuple((plus[n]+minus[n]+int(i==j))/2-mu[1-n] for n in (0,1))
    predicted = [v*Fraction(99,10000) for v in products(difference(p),difference(q))]
    check(max(predicted[0],d[0])<=min(predicted[1],d[1]),"rank-one prediction misses")
    return tuple(v*DEN for v in d)


def menus(sets):
    # Only nonempty winner sets. Every minimum hitting set is listed.
    for n in range(7):
        covers = [c for c in combinations(ALL,n) if all(s.intersection(c) for s in sets)]
        if covers:
            return covers


def audit(read,source,row):
    pair,x,choices = row["pair"],row["visible"],row["picks"]
    check(x==list(map(list,context(read,pair))),"visible transcript")
    check(all(type(k)==int and k in ALL for k in choices.values()),"invalid action")
    k = choices["learner"]
    reply = query(read,pair,k)
    interval,bit = verify(x,k,reply)
    # Hindsight after the reader is committed. No further policy calls.
    wins = []
    for n in ALL:
        d,ok = (interval,bit) if n==k else verify(x,n,query(read,pair,n))
        check(d==independent(source,pair,n),"interval mismatch")
        if ok:
            wins.append(n)
    return dict(pair=pair,choice=k,cost=5,reply=reply,interval=interval,
                excludes=bit,revived_if_erased=["pure"] if bit else [],
                substitutes=[j for j in wins if j!=k],winners=wins)


def summarize(rows,records,false):
    wins = [set(r["winners"]) for r in records]
    viable = [s for s in wins if s]
    picks = [r["choice"] for r in records]
    methods = {name:[r["picks"][name] for r in rows] for name in rows[0]["picks"]}
    methods.update({"constant"+str(k):[k]*len(rows) for k in ALL})
    hits = {name:[int(k in s) for k,s in zip(actions,wins,strict=True)]
            for name,actions in methods.items()}
    scores = {name:sum(h) for name,h in hits.items()}
    baseline = max((m for m in scores if m!="learner"),key=scores.get)
    def arm(name):
        trained = name in ("learner","sham")
        return dict(value=scores[name],costs=dict(training_coefficients=9842 if trained else 0,
                    coefficients_per_case=5,updates=2812 if trained else 0))
    paired = dict(candidate=arm("learner"),baseline=arm(baseline),valid=false==0,
                  signal=max(0,scores["learner"]-scores["frozen"]),noise=false,uncertainty=0)
    def diff(m):
        d = [a-b for a,b in zip(hits["learner"],hits[m],strict=True)]
        return dict(gains=d.count(1),losses=d.count(-1),changed=sum(
            a!=b for a,b in zip(picks,methods[m],strict=True)))
    misses = [s for s,k in zip(wins,picks,strict=True) if s and k not in s]
    # An exact information set uses every visible endpoint, not just the chosen action.
    groups = {}
    for r,s in zip(rows,wins,strict=True):
        groups.setdefault(tuple(map(tuple,r["visible"])),[]).append(s)
    return paired,dict(scores=scores,baseline=baseline,oracle=len(viable),
        chosen=[picks.count(n) for n in ALL],delta={m:diff(m) for m in methods if m!="learner"},
        winner_histogram=Counter(map(len,wins)),menu=menus(viable),
        diagonal_only=sum(max(s)<3 for s in viable),cross_only=sum(min(s)>=3 for s in viable),
        cross_example=next((r["pair"] for r,s in zip(records,wins) if s and min(s)>=3),None),
        no_test=[r["pair"] for r,s in zip(records,wins) if not s],
        visible_groups=len(groups),ambiguous_groups=sum(
            len(g)>1 and not set.intersection(*g) for g in groups.values()),
        avoidable=len(misses),repair_menus=menus(misses),
        repair_counts=[sum(n in s for s in misses) for n in ALL],
        exclusive=[sum(s=={n} for s in viable) for n in ALL])


def run():
    check(pin("sealed287.json")==SEAL,"wrong seal")
    data = json.loads(Path("sealed287.json").read_bytes())
    check(data["plan"]==pin(PLAN) and data["policy"]==pin("relay287.holo"),"pins")
    check(all(pin(f)==h for f,h in data["inputs"].items()),"reader dependencies")
    read,source = archive(),panel()
    false = sum(verify(context(read,(a,a)),k,query(read,(a,a),k))[1]
                for a in range(76) for k in ALL)
    trials = dict(plan_sha256=pin(PLAN),trials=["seed287-single-pass"],rows={})
    results = dict(seal=SEAL,reader=data["policy"],denominator=DEN,
                   single_false=false,panels={},events=[])
    check(len(data["rows"])==684,"coverage")
    for start,ids,key in zip((0,342),SPLITS[1:],json.loads(PLAN.read_bytes())["holdouts"],strict=True):
        rows = data["rows"][start:start+342]
        check([tuple(r["pair"]) for r in rows]==list(permutations(ids,2)),"unexpected panel")
        records = [audit(read,source,r) for r in rows]
        pair,summary = summarize(rows,records,false)
        results["panels"][key] = summary
        results["events"].extend(records)
        trials["rows"][key] = pair
        print(key,summary["scores"],summary["oracle"],summary["menu"])
    save("events287.json",results)
    save("pairs287.json",trials)
    print("single false",false)


if __name__=="__main__":
    run()
