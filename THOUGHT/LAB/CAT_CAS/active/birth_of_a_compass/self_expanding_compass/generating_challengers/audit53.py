"""Post-grade only. Distinguish a missing measurement from late access.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid signs, self-imposed erasures and counterfactuals
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run53.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a rival law from a masked explanation and buy a separating measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
from collections import Counter,defaultdict
from math import lcm
from source53 import require,fetch,seal,pin,HERE,inspect,WINDOW,HORIZON
from run53 import restore,READER,worlds,FIRST,LONG,PAIRS,TRI,FIVE
from thirteenth53 import load
from verify50 import scalar
from clock53 import check_union

PAIRED = (PAIRS,TRI,FIVE)


def audit(mode):
    bags,refs = restore()
    score,tag = fetch("results53")
    relation,rules,level,feature,learner,params,reader = load()
    require(reader==READER and refs==score["sources"],"wrong tests")
    records = []
    categories = defaultdict(Counter)
    counts = Counter()
    for i,bag in enumerate(bags):
        sides = dict(worlds(FIRST+10*i))
        for name,entry in bag.items():
            signs = inspect(entry,feature,learner,rules,params)
            truth = sides[name]
            require(all(x==2*truth[LONG-WINDOW+t]-1 for t,x in signs),"incorrect paid reading")
            table,n,bill,flag = entry["rows"]["active"]
            note = entry["notes"]["active"]
            counts.update(checked=1,paid=n,signs=len(signs),training=bill,
                          delayed=int(note["witness"][0][0]==2048))
            if not note["promoted"]:
                continue
            first,d0,p0,_,_ = note["promoted"][0]
            start = note["witness"][0][0]
            _,d,p,_,_ = note["promoted"][-1]
            a,_,phase,q = relation
            if p==phase and a*d<=639:
                d,p = d*a,q
            slots = scalar(signs,d,p)
            if flag:
                require(slots is not None,"contradiction")
                c = [slots.get(r,0) for r in range(d)]
                forced = check_union([(c,p)])
                require(forced==tuple(table[1][1:]),"unsupported forecast")
                counts["checked_expanded"] += 1
            # Development diagnostic. These multiples are supplied after evaluation.
            # Restrict to first proposals that can admit all three widths.
            if d0*5<=639 and name in (*PAIRS,*TRI,*FIVE):
                gap = lcm(2*d0,3*d0,5*d0)
                possible = []
                for origin in (first,start,0):
                    feasible = sum(t-gap>=origin for t in range(WINDOW,WINDOW+HORIZON))
                    possible.append(feasible)
                # Moving the observation window is a geometric upper bound, not a buyer.
                counts.update(eligible=1,after_full=int(possible[0]==HORIZON),
                              delay_full=int(possible[1]==HORIZON),origin_full=int(possible[2]==HORIZON),
                              after_cells=possible[0],delay_cells=possible[1],origin_cells=possible[2])
                records.append([i,name,d0,p0,first,start,gap,possible])
        for left,right in PAIRED:
            a,b = sides[left],sides[right]
            item = bag[right]
            pred = item["rows"]["active"][0]
            wrong = bool(pred and pred[1][1:]!=[2*x-1 for x in b[LONG:]])
            obs = item["notes"]["active"]["witness"]
            actual = inspect(item,feature,learner,rules,params)
            def separates(t):
                return a[LONG-WINDOW+t]!=b[LONG-WINDOW+t]
            touched = sum(separates(t) for t,*_ in obs)
            valued = sum(separates(t) for t,_ in actual)
            twin = bag[left]["notes"]["active"]
            same = obs==twin["witness"]
            require(touched or same,"unobserved change")
            kind = "missed" if not touched else "blank" if not valued else "seen"
            categories[right].update({kind:1,"wrong_"+kind:int(wrong),"same":int(same),
                                      "wrong_same":int(same and wrong),"wrong":int(wrong)})
    aggregate = score["totals"]["all/active"]
    require(all(counts[k]==aggregate[k] for k in ("paid","training")) and
            sum(v["wrong"] for v in categories.values())<=aggregate["wrong"],"score")
    for k,c in categories.items():
        require(c["wrong"]==score["totals"][k+"/active"]["wrong"],"wrong count")
    print(dict(counts),{k:dict(c) for k,c in categories.items()},flush=True)
    seal("audit53",dict(digest=tag,code=pin(HERE/"audit53.py"),counts=counts,
                          categories=categories,calendars=records),mode)


if __name__=="__main__":
    audit(sys.argv[1])
