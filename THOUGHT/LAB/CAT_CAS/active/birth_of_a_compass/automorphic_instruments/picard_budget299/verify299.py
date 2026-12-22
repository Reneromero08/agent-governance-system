"""Fail closed before outcomes. Check every sealed stage and every branch.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify299.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict the paired error of hidden Gaussian prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard spectrum on 62.30 <= r < 64.30
OFF-FRAME: numerical diagnostic under supplied automorphy and noise assumptions
"""
import json,sys
from pathlib import Path
import numpy as np
from itertools import combinations
sys.path.insert(1,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,pin,save

FILES=["budget299.json","waves299.json","values299.json","census299.json","answers299.json"]
SEALED=["47a6634e65508246859601eca6dc01e8f064c33a0338c11de99be5b21d3fa2cf","2a4a06a66fa4763488caeef89d3bc97b6052805a2ead303df507f10552a0367d","89d6cb58fed1638cb51bc27710dfe662edd2ca9ca125a0cfae0d580b1c5ea691"]
TOL=1e-5


def load(name):
    obj=json.loads(Path(name).read_bytes())
    json.dumps(obj,allow_nan=False)
    check(all(pin(Path("..")/p)==v for p,v in obj["inputs"].items()),"source changed")
    data={"waves299.json"} if name=="values299.json" else set()
    check({Path(p).name for p in obj["inputs"] if p.endswith(".json")}==data,"guard data")
    check(set(obj["denied_probes"])==set(FILES)-data,"guard traps")
    return obj


def bijection(lists):
    n=len(lists[0])
    if n<6 or any(len(x)!=n or min(x)<62.30 or max(x)>=64.30
                  or min(np.diff(x))<=2e-7 for x in lists):
        return False
    for x,y in combinations(lists,2):
        match=abs(np.subtract.outer(x,y))<1e-7
        if not np.array_equal(match,np.eye(n,dtype=bool)):
            return False
    return True


def audit(b,w,v,c,g):
    check(b["plan"]==pin("PLAN299.md") and b["ok"] and b["leak"]<1e-8,"preflight")
    norms=[a["norm"] for a in b["labels"]]
    check(norms==v["norms"]==g["norms"]==sorted(set(norms)) and len(norms)==15,"panel")
    for i,a in enumerate(b["labels"]):
        check(a["budget"]==max(u["mean"][i]+u["gap"][i] for u in b["grids"])
              and a["yes"]==(a["budget"]<TOL) and (not a["yes"] or a["live"]>.1),"budget")
    for obj in (w,g):
        check([r["seed"] for r in obj["rows"]]==[s for s,x in obj["minima"] if x<1e-10],"census")
    check([r["seed"] for r in w["rows"]]==[r["seed"] for r in v["rows"]],"row labels")
    alt=[u["r"] for u in c["rows"]]
    check(alt==[s for s,x in c["minima"] if x<1e-12],"singular census")
    check(w["ok"] and all(r["ok"] for r in w["rows"]),"masked")
    check(all("failure" not in r for r in g["rows"]),"reference")
    for i,m in enumerate((27,29)):
        for p in ("odd","even"):
            d=int(p=="odd")
            free=[[a,z] for a in range(1+d,m+1) for z in range(d,a+1-d)
                  if a*a+z*z<=m*m and all((a*a+z*z)%q for q in norms)]
            check(free==w["addresses"][i][p],"mask")
            check(all(len(r["fits"][i][p]["coef"])==len(free) for r in w["rows"]),"width")
    lists=[[r["fits"][i]["r"] for r in obj["rows"]] for obj in (w,g) for i in range(2)]+[alt]
    print("census",list(map(len,lists)))
    if not bijection(lists):
        print(lists[0],lists[2],lists[-1])
        raise ValueError("no three-way census")
    for bad in [alt[1:],alt[:1]+alt[:-1],[alt[0]+1e-5]+alt[1:],alt[::-1]]:
        check(not bijection(lists[:-1]+[bad]),"dead coverage test")
    residual=max(u["direct"] for u in c["rows"])
    drift=float(np.ptp(lists,axis=0).max())
    reference=0.
    for row in g["rows"]:
        x,y=row["fits"]
        reference=max(reference,*x["errors"],*y["errors"],*(
            float(abs(np.subtract(x[key],y[key])).max()) for key in ("odd","even","full")))
    leak=max(max(f["locator_leak"],f["odd"]["coupling"],f["even"]["coupling"])
             for row in w["rows"] for f in row["fits"])
    check(max(residual,reference)<1e-6 and leak<1e-8,"reference or leakage")
    return dict(n=len(alt),drift=drift,reference=reference,leak=leak,direct=residual,levels=lists)


def run():
    pins={p:pin(p) for p in FILES+["verify299.py","CONTROL299.md","PLAN299.md"]}
    for p,expected in zip(FILES[:3],SEALED,strict=True):
        check(pins[p]==expected,"unsealed inputs")
    b,w,v,c,g=map(load,FILES)
    coverage=audit(b,w,v,c,g)
    print(coverage["n"],coverage["drift"],coverage["reference"])
    def table(data,key):
        return np.array([[x[key] for x in row["fits"]] for row in data["rows"]])
    q,truth,sham=table(v,"full"),table(g,"full"),table(v,"sham")
    check(q.shape==truth.shape==sham.shape==(coverage["n"],2,15,2),"dimensions")
    def errors(a):
        return abs(a[:,:,None]-truth[:,None,:]).max(axis=(1,2,4))
    delta=q[:,:,None]-truth[:,None,:]
    dm=abs(delta.mean(axis=-1))
    dg=abs(delta[...,0]-delta[...,1])/2
    check(np.allclose(dm+dg,abs(delta).max(axis=-1),atol=1e-14,rtol=1e-14),"diamond")
    observed=errors(q)
    controls=dict(sham=errors(sham),shift=errors(np.roll(q,-1,axis=0)),zero=errors(q*0))
    motion=abs(q-sham).max(axis=-1).min(axis=(0,1))
    cases=[]
    for i,a in enumerate(b["labels"]):
        worst=float(observed[:,i].max())
        loc=np.unravel_index((dm+dg)[...,i].argmax(),dm.shape[:-1])
        counts={k:int((z[:,i]<TOL).sum()) for k,z in controls.items()}
        if a["yes"] or i<2:
            check(a["live"]>.1 and motion[i]>1e-4 and max(counts.values())<len(q),"control")
        row=dict(**a,actual=worst,ratio=a["budget"]/worst,covered=worst<=a["budget"],
                 passed=worst<TOL,successes=int((observed[:,i]<TOL).sum()),
                 location=coverage["levels"][-1][loc[0]],observedMean=float(dm[loc+(i,)]),
                 observedGap=float(dg[loc+(i,)]),controls=counts,motion=float(motion[i]))
        cases.append(row)
        print(a["norm"],a["budget"],worst,row["successes"],row["covered"],counts)
    report={}
    for name in ["yes","radius","legacy","raw","box","always","never"]:
        def predict(x):
            if name in ("always","never"):
                return name=="always"
            return x[name]<TOL if name in ("raw","box") else x[name]
        pairs=[(predict(x),x["passed"]) for x in cases]
        report[name]=dict(correct=sum(u==y for u,y in pairs),yes=sum(u for u,y in pairs),
                          falseYes=sum(u and not y for u,y in pairs),
                          falseNo=sum(not u and y for u,y in pairs))
    primary=report["yes"]
    numeric=sum(x["covered"] for x in cases)
    useful=numeric==15 and 3<=primary["yes"]<=12 and primary["falseYes"]==0 and primary["correct"]>=12
    anchors=table(g,"anchor_gap")
    print("covered",numeric,"useful",useful,report)
    save("score299.json",dict(pins=pins,coverage=coverage,cases=cases,observed=observed.tolist(),
         comparisons=report,covered=numeric,useful=useful,minAnchor=float(anchors.min()),
         maxAnchor=float(anchors.max()),controlPasses={k:int((z<TOL).sum()) for k,z in controls.items()}))


if __name__=="__main__":
    run()
