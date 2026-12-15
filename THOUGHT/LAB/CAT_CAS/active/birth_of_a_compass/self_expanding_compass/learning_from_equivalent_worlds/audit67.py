"""Verify opening scores from an explicit expansion of each possible fault.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
import numpy as np
from source67 import require,digest,parent
from origin66 import cohort,PRIOR
from exchange66 import KEY
from rank67 import CAP,openings
from search67 import Job
from contest67 import take,evaluate

EXCHANGE = "7ee2884fe226a72925c0b3d3feac771f7a0be8a367138cb54e3fb150d172c9ac"


def literal(x):
    n = x.shape[1]
    return np.bincount((x+4*np.arange(n)).ravel(),minlength=n*4).reshape(n,4)


def numbers(raw,a,t):
    n = raw.shape[1]//2
    r = t-1
    bins = literal((raw-raw[:,a:a+1])%4)
    out = []
    for j,x in enumerate(bins):
        z = len(raw)-x
        if j%n==a or max(x)>CAP[r] or max(len(raw)+z+3*r*x)>4**r:
            continue
        d = z+3*r*x
        out.append((int(d@d),int(max(d)),int(x@x),j))
    return [x[-1] for x in sorted(out)]


def verify(job,a,original,prices):
    n,m = job.n,job.m
    q = numbers(job.raw,a,job.k)
    require(len(q)==prices["legal"] and q[:len(original["tried"])]==original["tried"],"forward")
    V = (job.raw-job.raw[:,a:a+1])%4
    count = 0
    r = job.k-2
    for b,obs in zip(prices["pool"],prices["features"],strict=True):
        value = numbers(job.raw,b,job.k).index(a) if b<n else 2*n
        best,peak,minimum = 0,0,2*n
        for y in range(4):
            match = V[:,b]==y
            clean = V[match]
            bad_contact = V[~match]
            bad_anchor = (bad_contact+y-bad_contact[:,b:b+1])%4
            x = literal(clean)
            z = literal(np.concatenate((bad_contact,bad_anchor),axis=0))
            d = z+3*r*x
            ok = (d.max(axis=1)+len(clean)<=4**r)&(x.max(axis=1)<=CAP[r])
            ok[[a,a+n,b%n,b%n+n]] = False
            count += 2*n*(len(clean)+2*len(bad_contact))
            if ok.any():
                best = max(best,int((d[ok]*d[ok]).sum(axis=1).min()))
                peak = max(peak,int(d[ok].max(axis=1).min()))
            else:
                best = peak = 10**15
            minimum = min(minimum,int(ok.sum()))
        require(tuple(obs)==(q.index(b),value,best,peak,-minimum),"explicit expansion")
    return count


def old_failures(engine,totals,learned,p):
    # Known solutions are used only for this retrospective upper bound,
    # after training. Never feed their moves or plan IDs into the score.
    legacy,tag = parent.fetch("results66")
    audit,seal = parent.fetch("exchange66")
    require((tag,seal,audit["origin"])==(PRIOR,EXCHANGE,KEY),"historical rows")
    rows = []
    for group,i,W,D,k,_ in cohort(legacy):
        for ex in audit["rows"]:
            if ex["found"] or (group,i)!=(ex["group"],ex["index"]):
                continue
            job = Job(engine,W,D,k)
            a,b = ex["new"],ex["old"]
            first,_ = take(totals,job,a)
            require(first["plan"]==ex["replan"] and not first["work"]["ok"],"baseline drift")
            trial = evaluate(job,a,first,totals,learned,p)
            totals["audit_labels"] += verify(job,a,first,trial["prices"])
            hint,_ = take(totals,job,a,[b])
            rows.append(dict(group=group,index=i,public=digest([W,D,k]),a=a,b=b,
                             rank=numbers(job.raw,a,k).index(b)+1,first=first,retry=trial,hint=hint))
    require(len(rows)==11,"comparison")
    return rows
