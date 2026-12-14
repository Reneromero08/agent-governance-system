"""Rebuild both cutoffs and reference controls in independent interval arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit_tail224.py transfer --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from collections import Counter
from fractions import Fraction as Q

from digitbase import HERE, check, finish, options, pins, require
from check_heights import roots, classify
from cross216 import PRIMES, TOL, powers, real
from cross218 import ACC, TAU, vector, loss, polynomials

SRC = ("audit_tail224.py","resolution224.json","check_heights.py","cross216.py","cross218.py")


def verify(qs,rec,lo,hi):
    item = rec if isinstance(rec,dict) else dict(kind=rec)
    span = classify([(real(Q(-2)),real(Q(2))),*map(roots,qs)])
    if span is None:
        require(item["kind"]=="empty","Missed empty set")
        return "empty"
    l,h = span
    ok = classify([span,(real(lo),real(hi))])
    if ok is None:
        label = "wrong_only"
    elif l>=real(lo) and h<=real(hi):
        label = "accurate_only"
    else:
        require(l<real(lo) or h>real(hi),"Unresolved containment")
        label = "both"
    require(label==item["kind"],"Reconstructed label")
    for k in ("wrong","good"):
        if k in item:
            x = Q(item[k])
            require(-2<=x<=2 and (lo<=x<=hi)==(k=="good") and all(loss(q,x)<0 for q in qs),
                    "Stored witness")
    return label


def factors(values,power):
    return [[1-real(w)*z+z*z for z in row] for w,row in zip(values,power,strict=True)]


def step(x,y):
    return [u*v for u,v in zip(x,y,strict=True)]


def run(args):
    name = "tail_"+args.stage+".json"
    out = "audit_"+name
    require(not args.write or not (HERE/out).exists(),"Output present")
    data = check(name)
    require(data["bounds"]==check("resolution224.json")["bounds"],"Disk replication")
    src = pins(*SRC,name,*data["sources"].keys())
    TOL.dps = 75
    z = powers()
    old = {(r["band"],r["packet"],r["prime"]):r for r in data["rows"]}
    require(len(old)==len(data["rows"]),"Duplicate")
    counts = Counter()
    bands = (218,220,222) if args.stage=="history" else (224,)
    for b in bands if args.write else reversed(bands):
        def get(k):
            f = f"t{b}_{k}.json"
            require(f in data["sources"],"Missing dependency")
            return check(f)
        catalogue = {f["index"]:f for f in get("catalogue")["forms"]}
        direct = {f["index"]:vector(f["ratios"]) for f in get("direct")["forms"]}
        sparse = list(get("sparse")["rows"])
        for layer in (get("queue"),get("strategy")["arms"]["midpoint"]):
            for v in layer["additions"]:
                require(sparse[v["packet"]]["abstained"],"Duplicate replacement")
                sparse[v["packet"]] = v["sparse"]
        items = list(enumerate(zip(sparse,get("weights")["rows"],strict=True)))
        for i,(s,ref) in items if args.write else reversed(items):
            if s["abstained"]:
                continue
            f,targets = catalogue[ref["index"]],direct[ref["index"]]
            fitted = list(map(Q,s["fit"]["weights"][:len(PRIMES)]))
            controls = [[Q(f[tag][p-1]) if p<37 else Q(ref["values"][str(p)][j]) for p in PRIMES]
                        for tag,j in (("first",0),("second",-1))]
            factors3 = [factors(x,z) for x in (fitted,*controls)]
            acc = [[TOL.mpc(1)]*8 for _ in range(3)]
            # Divide the target term out of the full 157 product.
            # The original calculation built a product skipping it.
            full = list(acc[0])
            for j in range(PRIMES.index(157),-1,-1):
                full = step(full,factors3[0][j])
            for j,p in enumerate(PRIMES):
                if p>=109:
                    r = old.pop((b,i,p))
                    vals = list(map(Q,ref["values"][str(p)]))
                    lo,hi = max(max(vals)-ACC,Q(-2)),min(min(vals)+ACC,Q(2))
                    require([str(lo),str(hi)]==r["accurate"],"Reference range")
                    q = [polynomials(u,z[j],targets,[TAU]*7) for u in acc]
                    short = verify(q[0],r["short"],lo,hi)
                    counts["short"] += 1
                    for u,c in zip(q[1:],r["controls"],strict=True):
                        verify(u,c["test"],lo,hi)
                        counts["control"] += 1
                    require(("outcome" in r)==(p<157),"Comparison coverage")
                    if p<157:
                        bank = [a/t for a,t in zip(full,factors3[0][j],strict=True)]
                        long = polynomials(bank,z[j],targets,[TAU]*7)
                        new = verify(long,r["long"],lo,hi)
                        common = verify(q[0]+long,r["joint"],lo,hi)
                        expected = ("no_short" if short=="empty" else "lost" if new=="empty" else
                                    "disjoint" if common=="empty" else "overlap")
                        require(r["outcome"]==expected,"Wrong alarm")
                        counts["extension"] += 1
                        counts["intersection"] += 1
                acc = [step(a,bank[j]) for a,bank in zip(acc,factors3,strict=True)]
        print(b,dict(counts),flush=True)
    require(not old and counts["short"]==len(data["rows"]),"Missing tests")
    finish(out,src,args.write,counts=dict(counts),dps=TOL.dps,
           scope="Recompute the short and long labels, controls and exact same-weight "
                 "intersection with mpmath intervals. Disk comparisons are a separate check.")


if __name__=="__main__":
    run(options(__doc__,("history","transfer")))
