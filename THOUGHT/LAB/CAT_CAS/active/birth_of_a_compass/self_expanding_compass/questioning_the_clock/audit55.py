"""Audit every active solver bill and every live expanded proposal from its receipts alone.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run55.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to reconsider an inherited rule and compress competing explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from source55 import HERE,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run55 import worlds,FIRST,restore,READER,PAIRS,TRI,FIVE,SEVEN,RESET,LONG,DOUBLE
from fifteenth55 import load


from audit54 import independent
from verify55 import weight
from fractions import Fraction


def contender(prefix,d,p,policy,ms):
    ratios,bits = policy
    old = Fraction(*weight(prefix,d,p,ms))
    require(old>0,"retired proposal")
    possible = []
    for a,b in ratios:
        n = a*d//b
        if 57<=n<=639 and n*b==a*d:
            for s in (-1,1):
                if p**a==s**b:
                    strength = Fraction(*weight(prefix,n,s,ms))
                    if strength>2**bits*old:
                        possible.append((strength,-n,s))
    if not possible:
        return d,p
    _,negative,sign = max(possible)
    return -negative,sign


def audit(mode):
    policy,(delay,share,ms,joint),_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results55")
    require(tags==grade["sources"] and key==READER,"archive")
    totals = Counter()
    groups = defaultdict(Counter)
    work = Counter()
    failures = []
    for i,bag in enumerate(bags):
        schedules = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            note = entry["notes"]["active"]
            pred,n,bill,released = entry["rows"]["active"]
            truth = schedules[name]
            require(note["witness"][0][0]==delay and all(x==2*truth[LONG-WINDOW+t]-1
                    for t,x in signs),"paid reading")
            work.update(note["work"])
            totals.update(checked=1,signs=len(signs),paid=n,training=bill)
            if not note["expanded"]:
                continue
            rows = groups[name]
            rows["attempts"] += 1
            for (d0,p0),(tick,d,p,count,used) in zip(note["original"],note["promoted"],strict=True):
                prefix = [(t,x) for t,x in signs if t<tick]
                require(len(prefix)==used and contender(prefix,d0,p0,policy,ms)==(d,p),"revised rule")
                require(count==weight(prefix,d,p,ms)[0],"survivors at nomination")
                totals.update(choices=1,revised=int((d,p)!=(d0,p0)))
                rows.update(revised=int((d,p)!=(d0,p0)))
            if not note["live"]:
                require(not pred,"empty release")
                rows["empty"] += 1
                continue
            first,d,p,before,at = note["promoted"][-1]
            count,answer = independent(signs,d,p,ms,range(WINDOW,WINDOW+HORIZON))
            require(count==note["live"] and (pred[1][1:] if pred else None)==answer,"independent mismatch")
            rows.update(live=1,release=released,unresolved=1-released)
            totals.update(live=1,release=released,survivors=count,shared=int(count>1 and released))
            totals["max_survivors"] = max(totals["max_survivors"],count if released else 0)
            if answer:
                if answer!=[2*x-1 for x in truth[LONG:]]:
                    rows["wrong"] += 1
                    failures.append([i,name,first,d,p,before,count])
            elif d*max(ms)<=639:
                for label,cut in (("joint",joint),("none",())):
                    _,alternative = independent(signs,d,p,cut,range(WINDOW,WINDOW+HORIZON))
                    rows[label+"_forced"] += int(bool(alternative))
                    rows[label+"_right"] += int(alternative==[2*x-1 for x in truth[LONG:]])
        for plain,changed in (PAIRS,TRI,FIVE,SEVEN,RESET,DOUBLE):
            a,b = schedules[plain],schedules[changed]
            obs = bag[changed]["notes"]["active"]["witness"]
            signs = inspect(bag[changed],feature,learner,rules,params)
            def different(t):
                return a[LONG-WINDOW+t]!=b[LONG-WINDOW+t]
            any_purchase = any(different(t) for t,*_ in obs)
            sign = any(different(t) for t,x in signs)
            groups[changed].update(touched=int(any_purchase),witnessed=int(sign),
                                    same=int(obs==bag[plain]["notes"]["active"]["witness"]))
    active = grade["totals"]["all/active"]
    require(active["n"]==totals["checked"] and active["work"]==sum(work.values()) and
            totals["training"]==active["training"] and totals["paid"]==active["paid"],"wrong bill")
    print("verified",dict(totals),"wrong within expansion",len(failures),"costs",work.most_common(10))
    seal("audit55",dict(results=ref,code=[pin(HERE/"audit55.py"),pin(HERE/"verify55.py"),
                        pin(HERE.parent/"learning_when_to_look"/"audit54.py")],totals=totals,expanded=groups,
                        work=work,failures=failures),mode)


if __name__=="__main__":
    audit(sys.argv[1])
