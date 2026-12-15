"""Audit every active solver bill and every live expanded proposal from its receipts alone.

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
import sys
from collections import Counter,defaultdict
from source54 import HERE,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run54 import worlds,FIRST,restore,READER,PAIRS,TRI,FIVE,SEVEN,RESET,LONG
from fourteenth54 import load


def independent(events,d,p,ms,targets):
    """Group by residue. Changing one column leaves all other columns unchanged."""
    obs = defaultdict(list)
    for t,x in events:
        obs[t%d].append((t,-x if p<0 and t%(2*d)>=d else x))
    places = defaultdict(list)
    for t in targets:
        places[t%d].append(t)
    mixed = {j for j,row in obs.items() if len({v for t,v in row})>1}
    if len(mixed)>1:
        return 0,None
    # Each hypothesis changes at most one bucket. Check local consistency
    # directly there. Add all unchanged buckets once, if they are feasible.
    counts = 0
    options = defaultdict(set)
    if not mixed:
        counts += 1
    for m in ms:
        if d*m>639:
            continue
        for j in mixed or range(d):
            for k in range(m):
                values = {-x if (t//d)%m==k else x for t,x in obs[j]}
                if len(values)>1:
                    continue
                counts += 1
                base = next(iter(values),0)
                for t in places.get(j,()):
                    options[t].add(-base if (t//d)%m==k else base)
    if not counts:
        return 0,None
    out = []
    for t in targets:
        if t%d not in mixed:
            row = obs[t%d]
            options[t].add(row[0][1] if row else 0)
        if 0 in options[t] or len(options[t])!=1:
            return counts,None
        out.append(next(iter(options[t]))*p**(t//d%2))
    return counts,out


def audit(mode):
    (delay,share,ms,joint),_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results54")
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
        for plain,changed in (PAIRS,TRI,FIVE,SEVEN,RESET):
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
    seal("audit54",dict(results=ref,code=pin(HERE/"audit54.py"),totals=totals,expanded=groups,
                        work=work,failures=failures),mode)


if __name__=="__main__":
    audit(sys.argv[1])
