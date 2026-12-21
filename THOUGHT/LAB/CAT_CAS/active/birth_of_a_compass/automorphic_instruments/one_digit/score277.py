"""Score every row and report failures. No fitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh score277.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test a common pairing against independently fitted even modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived 76 levels only, no spectral search
OFF-FRAME: resolves numeric coordinates of a parity pair at a shared spectral parameter
"""
from itertools import combinations
from pathlib import Path
import json
import numpy as np
from joint277 import E, N
from peel227 import need, encoded, digest, mode, save

EDGES = list(combinations(range(4),2))


def matrix(r):
    c = np.array(r["coeff"])
    z = np.zeros((4,4))
    for (i,j),v in zip(E,c[4:-1],strict=True):
        z[i,j] = z[j,i] = 2*(v+int(i==j))
    return z,2*z-4*np.outer(c[:4],c[:4])


def predict(s,g,signs):
    # The restricted observer can see only s and abs(g).
    d = np.abs(g)*np.array(signs)
    return (np.outer(s,s)+np.outer(d,d))/2


def stats(err):
    i = int(np.argmax(err))
    return dict(n=len(err),within=sum(float(x)<=.03 for x in err),
                worst=float(err[i]),median=float(np.median(err)))


def score(data,arm):
    errors = {k:[] for k in ("joint","original","opposite","shifted","squares","reserved","anchor")}
    unresolved,wrong,changed,failed,trace_miss = [],[],[],[],[]
    for w,r in zip(data["pred"],data["rows"],strict=True):
        n = w["id"]
        need(n==r["id"],"ID")
        gas = w["gas"][arm]
        if gas is None:
            unresolved.append(n)
            continue
        s,g = gas
        z,K = matrix(r)
        signs = np.array(w["signs"])
        joint = predict(s,g,signs)
        full = predict(s,g,np.sign(g))
        shifted = predict(s,g,data["pred"][(n+1)%76]["signs"])
        need(np.array_equal(joint,predict(s,g,-signs)),"global swap")
        need(np.array_equal(joint,predict(s,[-g[0],*g[1:]],signs)),"input suppression")
        errors["squares"].extend(abs(np.diag(joint-z)))
        for i,j in EDGES:
            tag = [n,N[i],N[j]]
            alt = s[i]*s[j]-joint[i,j]
            need(abs(alt-predict(s,g,signs*np.where(np.arange(4)==i,-1,1))[i,j])<1e-12,
                 "single swap")
            if signs[i]*signs[j]*K[i,j]<=0:
                wrong.append(tag)
            if full[i,j]!=joint[i,j]:
                changed.append(tag)
            err = abs(joint[i,j]-z[i,j])
            if err>=abs(alt-z[i,j]):
                failed.append(tag)
            if err>.03:
                trace_miss.append(tag)
            errors["anchor" if i==0 else "reserved"].append(err)
            for k,x in (("joint",joint[i,j]),("original",full[i,j]),
                        ("opposite",alt),("shifted",shifted[i,j])):
                errors[k].append(abs(x-z[i,j]))
    return dict(unresolved=unresolved,wave_wrong=wrong,gas_changed=changed,
                opposite_as_good=failed,misses=trace_miss,
                detail={k:stats(v) for k,v in errors.items()})


def diagnostics(d):
    # Post-run cross-checks. Do not replace any failed rows.
    from joint277 import load, BOXES, U, SHIFT
    need(list(np.rint(9500000*np.cos(np.arange(1535)*np.log(25)/4)).astype(int))
         ==SHIFT,"graph perturbation")
    old = sum((load(k[:-5]) for k in BOXES),[])
    new = load("earlier_cosine252")+load("later_cosine252")
    counts = dict(edges=0,forced_signs=0,clean_inside=0,plus_inside=0,minus_inside=0)
    def stats_row(w):
        s,g = w
        return np.array(s),np.array(g)
    usable,spans,negative = [],[],[]
    small = []
    for w,r,a,b in zip(d["pred"],d["rows"],old,new,strict=True):
        n = w["id"]
        need(w["seed"]==a["seed"]==b["seed"],"box seed")
        z,K = matrix(r)
        negative.extend([[n,N[i]] for i,x in enumerate(K.diagonal()) if x<0])
        if not r["misses"] and r["rank_error"]<1e-4:
            usable.append(n)
        if any(h is None for h in w["gas"]):
            continue
        signs = np.array(w["signs"])
        mats = [predict(*stats_row(h),signs) for h in w["gas"]]
        for i,j in EDGES:
            span = float(abs(mats[1][i,j]-mats[2][i,j]))
            if span>.06:
                spans.append([n,N[i],N[j],span])
        for i,(row,y) in enumerate(((a,3),(b,2),(b,4)),1):
            x = 1 if i==1 else 0
            u,v = row["coefficients"][x],row["coefficients"][y]
            lo,hi = row["coefficients"][y+1]
            products = [l*h for l in u for h in v]
            left,right = lo*U-max(products),hi*U-min(products)
            margin = (left if signs[i]>0 else -right)
            counts["edges"] += 1
            counts["forced_signs"] += int(margin>0)
            small.append((4*margin/U**2,n,N[i]))
            for k,m in zip(("clean","plus","minus"),mats,strict=True):
                counts[k+"_inside"] += int(max(abs(m[0,i]-2*lo/U),abs(m[0,i]-2*hi/U))<=.03)
    return dict(anchor=counts,least_margin=min(small),both=usable,
                negative=negative,incompatible=spans)


def summary():
    raw = Path("joint277.json").read_bytes()
    d = json.loads(raw)
    need(digest(encoded(d["pred"]))==d["seal"],"prediction pin")
    for f,h in d["pins"].items():
        need(digest(Path(f).read_bytes())==h,"drift "+f)
    rows = d["rows"]
    need([r["id"] for r in rows]==list(range(76)),"incomplete")
    checks = {}
    for k in ("fit","proj","rank_error","cubic","rad"):
        values = [abs(r[k]) for r in rows]
        i = int((np.argmin if k=="rad" else np.argmax)(values))
        checks[k] = [i,values[i]]
    checks["bad_boxes"] = [r["id"] for r in rows if r["misses"]]
    checks["bad_rank"] = [r["id"] for r in rows if r["rank_error"]>=1e-4]
    checks["min_edge"] = min(float(abs(matrix(r)[1][i,j])) for r in rows for i,j in EDGES)
    return dict(source=digest(raw),checks=checks,diagnostics=diagnostics(d),
                arms={name:score(d,k) for k,name in enumerate(("clean","plus","minus"))})


if __name__=="__main__":
    write = mode()
    d = summary()
    save("score277.json",encoded(d),write)
    print(d["checks"])
    for k,a in d["arms"].items():
        print(k,{j:len(v) for j,v in a.items() if j!="detail"},a["detail"])
