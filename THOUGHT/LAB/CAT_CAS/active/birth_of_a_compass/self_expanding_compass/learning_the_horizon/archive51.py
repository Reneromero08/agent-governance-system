"""Intervene on synthetic completions of each clock found in the parent's purchases.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from frame51 import (previous,require,READER,HISTORY,lineage,older,checksum,vote,transform,
                     WINDOW,HORIZON,project)
from identify51 import apply,identify,missing,disagree
from grow50 import GUARD
from distances50 import fold
from quotient51 import factors,adverse


def graph(d,p,work):
    """Only this forward model needs to know how a clock projects."""
    def send(x):
        r = dict(cycle=x,p=p)
        work["synthetic"] += 1
        work["project"] += 4*HORIZON
        return tuple(project(r,j) for j in range(WINDOW,WINDOW+HORIZON))
    learned,steps,cost = identify(d,send)
    work.update(cost)
    require(steps<=1+(d-1).bit_length(),"search overrun")
    return learned


def events(info,feature,atoms,edits):
    trail = info["witness"]
    require(checksum([trail,info["last"]])==info["trace"],"payment mismatch")
    readings = []
    for t,a,s,f,ask,v,k in trail:
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,mult in atoms:
            if not x and (site,fee)==(s,f):
                x = mult*(2*a-33)
        require(ask==int(not x) and k==2*ask and (ask or not v),"unpaid")
        if x or v:
            readings.append((t,x or feature[2]*v))
    require(len(readings)==info["nonblank"],"missing event")
    return readings


def trace(data,promotions,audited,written):
    """Compute influence before the next question. Score a possible release at the end."""
    records = []
    alternative = None
    for j,(t,d,p,k,m) in enumerate(promotions):
        past = [(u,x) for u,x in data if u<t]
        require(m==len(past),"past")
        work = Counter()
        model = graph(d,p,work)
        cells = fold(past,d,p,work)["cycle"]
        holes = cells.count(0)
        need = missing(model,cells)
        work["dependencies"] += 3*len(model)
        pair = disagree(model,cells)
        require((pair is None)==(not need),"rival")
        final = cells.copy()
        live = True
        for u,x in data[m:]:
            y = x*p**(u//d%2)
            if final[u%d] not in (0,y):
                live = False
                break
            final[u%d] = y
        extra = dict(left=None,critical=None,folds=[],revealing=0)
        if live:
            require(j==len(promotions)-1,"a live clock was discarded")
            free = missing(model,final)
            extra.update(left=final.count(0),critical=len(free))
            if audited and not written and not free:
                alternative = list(apply(model,final))
            # Retrospective counterexamples, never used for the alternative.
            if free:
                for h,q,small in factors(final,p):
                    if 0 not in small:
                        one,two = adverse(final,p,h,q,small,min(free))
                        require(apply(model,one)!=apply(model,two),"silent rival")
                        extra["folds"].append([h,q])
                extra["revealing"] = int(bool(extra["folds"]))
        records.append(dict(t=t,d=d,p=p,paid=m,holes=holes,need=len(need),
                model=model,work=work,rival=pair[0] if pair else None,**extra))
    return dict(steps=records,alternative=alternative,audited=audited,written=written)


def historical():
    bank,tag = previous("predict50")
    require(tag==HISTORY and bank["reader"]==READER and bank["inputs"]==older(),"archive drift")
    feature,(atoms,_),_,params = lineage()
    records = []
    for i,bag in enumerate(bank["archive"]):
        for name,part in bag.items():
            info = part["notes"]["learned"]
            if info["promoted"]:
                data = events(info,feature,atoms,params[0][1][0][1:])
                audit = info["used"]-info["early"]==GUARD
                written = bool(part["rows"]["learned"][0])
                records.append([i,name,trace(data,info["promoted"],audit,written)])
    return records
