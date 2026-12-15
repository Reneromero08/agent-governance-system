"""Post-grade falsifier. Look outside the selected base using only already purchased signs.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
import sys
from source57 import HERE,seal,fetch,pin,require,WINDOW,HORIZON,inspect
from run57 import FIRST,LONG,restore,worlds,READER,DOUBLE,THREE,CROSS,QUAD,LIFT
from seventeenth57 import load


def masks(h):
    odd = sum(1<<k for k in range(h,4095,2*h))
    even = sum(1<<k for k in range(2*h,4095,2*h))
    return odd,even


PAIRS = {h:masks(h) for h in range(1,640)}


def search(events):
    # A pair h returns apart with the wrong relative orientation rules
    # out the whole law. Consume every distance, including missed returns.
    positives = sum(1<<t for t,x in events if x>0)
    negatives = sum(1<<t for t,x in events if x<0)
    same = opposite = 0
    for t,x in events:
        a,b = (positives,negatives) if x>0 else (negatives,positives)
        same |= a>>t
        opposite |= b>>t
    candidates = []
    for h,(odd,even) in PAIRS.items():
        if opposite&even:
            continue
        plus,minus = not opposite&odd,not same&odd
        if not (plus or minus):
            continue
        field = positives|negatives
        step = h
        while step<4095:
            field |= field>>step
            step *= 2
        saving = len(events)-(field&((1<<h)-1)).bit_count()
        if plus:
            candidates.append((saving,h,1))
        if minus:
            candidates.append((saving,h,-1))
    return sorted(candidates,key=lambda a:(-a[0],a[1],-a[2]))


def read(events,h,p):
    row = {}
    for t,x in events:
        sign = x*p**(t//h%2)
        if row.setdefault(t%h,sign)!=sign:
            return None
    return [row.get(t%h,0)*p**(t//h%2) for t in range(WINDOW,WINDOW+HORIZON)]


def project(signs,options,margin):
    if not options:
        return
    agreed = None
    for saving,h,p in options:
        if saving+margin<options[0][0]:
            break
        candidate = read(signs,h,p)
        require(candidate is not None,"false period")
        if 0 in candidate or (agreed and agreed!=candidate):
            return
        agreed = candidate
    return agreed


def run(mode):
    inst,spec,_,_,_,rules,level,feature,learner,params,key = load()
    bags,tags = restore()
    grade,ref = fetch("results57")
    require(tags==grade["sources"] and key==READER,"reading")
    totals = Counter()
    groups = defaultdict(Counter)
    evidence = []
    hard = {DOUBLE[1],THREE[1],CROSS[1],QUAD[1],LIFT[1]}
    for i,bag in enumerate(bags):
        sched = dict(worlds(FIRST+10*i))
        for name,item in bag.items():
            other = item["rows"]["free"]
            note = item["notes"]["active"]
            guess,n,bill,released = item["rows"]["active"]
            totals.update(checked=1,equivalent=int(item["notes"]["free"]["trace"]==note["trace"]
                           and other[:2]==[guess,n]),cheaper=int(bill>other[2]))
            signs = inspect(item,feature,learner,rules,params)
            options = search(signs)
            best = options[0][0] if options else -1
            if i==0:
                truth = {(h,p) for h in range(1,640) for p in (1,-1) if read(signs,h,p) is not None}
                require({(h,p) for _,h,p in options}==truth and
                        all(g==len(signs)-len({t%h for t,x in signs}) for g,h,p in options),"search")
            given = None
            if guess:
                p,word = guess
                given = [word[t%len(word)]*p**(t//len(word)%2) for t in range(1,129)]
            group = ["all"]
            if name in hard:
                group.append("hard")
            if note.get("extended"):
                group.append("widened")
            if name in ("fair","late","stale","stale_error","interrupted"):
                group.append("negative")
            # Select before looking at outcomes. Flat independent signs per
            # occupied slot. Description savings relative to listing the signs.
            best_read = project(signs,options,0)
            supported = best_read if best>=level else None
            broad = project(signs,options,level) if best>=level else None
            counted = []
            if note.get("extended"):
                _,d,p,*_ = note["promoted"][-1]
                for m,edits,gaps in note["final"]:
                    width = m*d
                    matches = [g for g,h,s in options if h==width and s==p**m]
                    require(len(matches)==1,"missing release option")
                    counted += matches
            selected = max(counted,default=-1)
            veto = given if not counted or selected>=level else None
            tie = given if given and given==supported else None
            future = [2*v-1 for v in sched[name][LONG:]]
            def grade_signs(x):
                return 0 if not x else 1 if x==future else -1
            scores = [grade_signs(k) for k in (given,best_read,supported,broad,veto,tie)]
            witness = False
            if scores[0]==-1:
                for g,h,p in options:
                    proposal = read(signs,h,p)
                    if all(x in (0,z) for x,z in zip(proposal,future,strict=True)):
                        witness = True
                        break
            for k in group:
                for j,score in enumerate(scores):
                    groups[k+"/"+str(j)].update(n=1,exact=int(score==1),wrong=int(score==-1),
                                        recovered=int(score==1 and scores[0]!=1),
                                        lost=int(score!=1 and scores[0]==1))
                rows = groups[k+"/"+str(scores[0])+"/cause"]
                rows.update(n=1,weak=int(best<level),elsewhere=int(bool(counted) and best>selected),
                            untested=int(bool(counted) and selected<level),
                            witness=int(witness),empty=int(not options))
            if scores[0]==-1 or scores[0]!=scores[2]:
                evidence.append([i,name,scores,selected,best,len(options),options[:3],witness])
    print(dict(totals),flush=True)
    for k in ("all","widened","hard","negative"):
        print(k,[[groups[k+"/"+str(j)][z] for z in ("exact","wrong")] for j in range(6)],
              dict(groups[k+"/-1/cause"]),flush=True)
    seal("returns57",dict(grade=ref,code=pin(HERE/"returns57.py"),totals=totals,
                         groups=groups,changes=evidence),mode)


if __name__=="__main__":
    run(sys.argv[1])
