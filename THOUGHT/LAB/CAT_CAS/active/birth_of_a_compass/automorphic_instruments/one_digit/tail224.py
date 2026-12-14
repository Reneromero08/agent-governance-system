"""Test two prime cutoffs on the same coefficient and bound a conservative tail rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail224.py transfer --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt

from digitbase import HERE, check, finish, options, pins, require
from gas_boxes208 import enclose, units
from queue216 import merge
from reach218 import BOX, P, PROBES, T, SITES, inputs, prefixes, prepare, sign
from score198 import align
from two_heights import ACC, FILES, HISTORY, describe

LIMIT, MARK, SCALE = 10000, 157, 10**18
KEYS = (*FILES,"catalogue","eleven")
SRC = ("tail224.py","TAIL224.md","two_heights.py","reach218.py","gas_boxes208.py","queue216.py",
       "shift212.py","verify_shift212.py","score198.py")
ACCURATE = ("both","accurate_only")


def sieve(m):
    a = [True]*(m+1)
    for i in range(2,isqrt(m)+1):
        if a[i]:
            for j in range(i*i,m+1,i):
                a[j] = False
    return tuple(i for i in range(2,m+1) if a[i])


PRIMES = sieve(LIMIT)


@lru_cache(None)
def power(n):
    # Strict rational upper bound on 1 / n^(5/2).
    k = isqrt(SCALE*SCALE//n**5)+1
    require((k-1)**2*n**5<=SCALE**2<k**2*n**5,"Rounding direction")
    return Q(k,SCALE)


@lru_cache(None)
def allowance(cut):
    # Conditional on both local roots having modulus 1. Bound the
    # logarithm of the ratio tail (or its reciprocal) at all sites.
    rest = sum(power(p) for p in PRIMES if p>cut)+Q(2,3*LIMIT*isqrt(LIMIT))
    b = 4*rest/(1-power(cut))
    require(0<b<1,"Log bound")
    return b,b/(1-b)


def diameter(p):
    u = power(p)
    return 8*u*(1+u*u)/(1-u)**4


def geometry(p,cut):
    b,extra = allowance(cut)
    diam = diameter(p)
    require(p<=cut and diam<extra,"Disk too small to imply full freedom")
    return dict(prime=p,cutoff=cut,log_bound=str(b),allowance=str(extra),
                diameter=str(diam),widened=str(T+(1+T)*extra))


def fits(aff,z,x,lo,hi,cut):
    qs = inputs(aff,z,[T]*7)
    require(len(qs)==14 and all(q[0][0]>0 for q in qs),"Strict convexity")
    answer = describe(qs,x,lo,hi)
    tol = T+(1+T)*allowance(cut)[1]
    inflated = inputs(aff,z,[tol]*7)
    # Independent endpoint check of the algebraic diameter argument.
    require(all(q[0][0]>0 for q in inflated),"Widening lost convexity")
    inside = [sign(q,t) for q in inflated for t in BOX]
    require(all(b<0 or a>=0 for a,b in inside),"Endpoint rounding unresolved")
    wide = all(b<0 for a,b in inside)
    require(wide or answer["kind"]=="empty","A narrow fit did not expand to the entire box")
    return qs,answer,wide


def controls(f,w):
    for j in (0,-1):
        weights = [Q(f["first" if j==0 else "second"][p-1]) if p<=31 else Q(w["values"][str(p)][j])
                   for p in P if p<=163]
        require(all(-2<=v<=2 for v in weights),"Control range")
        yield {p:a for p,_,a in prefixes(weights)}


def longer(values,p):
    rest = [(q,Q(x)) for q,x in zip(P,values) if q<=MARK and q!=p]
    require([q for q,_ in rest]==[q for q in PRIMES if q<=MARK and q!=p],"Long prefix")
    return prepare(enclose([q for q,_ in rest],[units(v,v) for _,v in rest]),p)


def row(h,x,aff,z,vals,ctrl,w):
    p = h["prime"]
    lo,hi = map(Q,h["accurate"])
    ref = list(map(Q,w["values"][str(p)]))
    require(lo==max(BOX[0],max(ref)-ACC) and hi==min(BOX[1],min(ref)+ACC),"Accuracy window")
    qs,s,wide = fits(aff,z,x,lo,hi,p)
    require(s==h["full"],"Short test drift")
    r = {k:h[k] for k in ("band","packet","prime","accurate","eligible","valid")}
    r.update(short=s["kind"],wide=wide,controls=[])
    for cs in ctrl:
        _,a,b = fits(cs[p],z,x,lo,hi,p)
        r["controls"].append(dict(test=a,wide=b))
    if p<MARK:
        other,a,b = fits(longer(vals,p),z,x,lo,hi,MARK)
        joint = describe(qs+other,x,lo,hi)
        if s["kind"]=="empty":
            outcome = "no_short"
        elif a["kind"]=="empty":
            outcome = "lost"
        elif joint["kind"]=="empty":
            outcome = "disjoint"
        else:
            outcome = "overlap"
        require(outcome=="overlap" or joint["kind"]=="empty","Intersection")
        require(joint["kind"] not in ACCURATE or
                (a["kind"] in ACCURATE and s["kind"] in ACCURATE),"Accuracy restored by intersection")
        r.update(long=a,long_wide=b,joint=joint,outcome=outcome)
    return r

def compare(rows):
    def counts(rs):
        return dict(n=len(rs),outcomes=dict(Counter(r["outcome"] for r in rs)),
                    long_accuracy=sum(r["long"]["kind"] in ACCURATE for r in rs),
                    survived_wrong=sum(r["joint"]["kind"]=="wrong_only" for r in rs),
                    long_wide=sum(r["long_wide"] for r in rs))
    return dict(all=counts(rows),misleading=counts([r for r in rows if r["short"]=="wrong_only"]),
                admits_accuracy=counts([r for r in rows if r["short"] in ACCURATE]))


def summarize(rows):
    wrong = [r for r in rows if r["short"]=="wrong_only"]
    def counts(rs):
        return dict(n=len(rs),wide=sum(r["wide"] for r in rs),
                    controls=dict(Counter(" / ".join(c["test"]["kind"] for c in r["controls"]) for r in rs)))
    comp = [r for r in rows if "outcome" in r]
    return dict(short=dict(Counter(r["short"] for r in rows)),all=counts(rows),misleading=counts(wrong),
                pooled=compare(comp),principal=compare([r for r in comp if r["prime"]==139]))


def run(args):
    from band224 import prior
    prior.frozen("TAIL224.md")
    records = "two_heights_"+args.stage+".json"
    out = "tail_"+args.stage+".json"
    require(not args.write or not (HERE/out).exists(),"Record exists")
    require(T==Q(1,100000) and ACC==Q(3,100) and tuple(p for p in PRIMES if p<=163)==P[:P.index(163)+1]
            and all(a>=5 for a,_ in SITES) and SITES[0]==(5,0),"Design")
    bands = HISTORY if args.stage=="history" else (224,)
    src = pins(*SRC,"band224.py",records,*(f"t{b}_{k}.json" for b in bands for k in KEYS))
    old = check(records)["rows"]
    table = {(r["band"],r["packet"],r["prime"]):r for r in old}
    require(len(table)==len(old),"Duplicate records")
    bounds = [geometry(p,c) for p in PROBES for c in sorted({p,max(p,MARK)})]
    rows = []
    for b in bands if args.write else reversed(bands):
        d = {k:check(f"t{b}_{k}.json") for k in KEYS}
        forms = align(d["catalogue"]["forms"],d["eleven"]["packets"],11)
        waves = {f["index"]:f["ratios"] for f in d["direct"]["forms"]}
        s,c = d["sparse"]["rows"],d["selection"]["rows"]
        for a in (d["queue"],d["strategy"]["arms"]["midpoint"]):
            s,c = merge(a,s,c)
        jobs = list(enumerate(zip(s,forms,d["weights"]["rows"],strict=True)))
        for i,(v,f,w) in jobs if args.write else reversed(jobs):
            if v["abstained"]:
                continue
            require(i==v["packet"] and f["index"]==w["index"],"Alignment")
            z = waves[w["index"]]
            ctrl = list(controls(f,w))
            vals = v["fit"]["weights"]
            for p,x,aff in prefixes(vals):
                rows.append(row(table.pop((b,i,p)),x,aff,z,vals,ctrl,w))
        print(b,len(rows),flush=True)
    require(not table,"Lost a short test")
    rows.sort(key=lambda r:(r["band"],r["packet"],r["prime"]))
    summary = summarize(rows)
    alarm = summary["pooled"]["misleading"]
    blind = alarm["outcomes"].get("overlap",0)>0 if alarm["n"] else None
    print(summary,flush=True)
    finish(out,src,args.write,rows=rows,summary=summary,bounds=bounds,overlap_prediction=blind,
           scope="Seven supplied gas ratios on two numerical meshes. Same variable at both cutoffs. "
                 "Controls replace the prefix, keeping the original accuracy window at p. "
                 "Independent tail disks assume Ramanujan and allow no extra prefix uncertainty. "
                 "A common witness is a finite model fit, not proof of an automorphic extension.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
