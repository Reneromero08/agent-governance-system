"""Compare a sealed instrument forecast and all numeric estimates to a blind full solve.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify298.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast which omitted Gaussian prime coordinates will transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 60.30 <= r < 62.30
OFF-FRAME: prospective numerical stability test under supplied automorphy
"""

from pathlib import Path
import json
import sys
import math
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,save,pin

LABELS = "79a8b9ec3c81d78a61a75519fadf847f6976ed01449d84ef0089e7dccdc71c4b"
TOL = 1e-5
FILES = ["labels298.json","waves298.json","values298.json","answers298.json"]
SECTORS = ("odd","even")


def load(name):
    obj = json.loads(Path(name).read_bytes())
    json.dumps(obj,allow_nan=False)
    check(all(pin(Path("..")/p)==v for p,v in obj["inputs"].items()),"file mismatch")
    data = {"waves298.json"} if name=="values298.json" else set()
    check({Path(p).name for p in obj["inputs"] if p.endswith(".json")}==data,"data access")
    check(set(obj["denied_probes"])==set(FILES)-data,"guard")
    return obj


def audit(labels,wave,values,answers):
    names = [t["norm"] for t in labels["labels"]]
    check(labels["ok"] and labels["minimum_live"]>.1,"preflight")
    check(names==values["norms"]==answers["norms"]==sorted(set(names)) and len(names)==15,"panel")
    for i,t in enumerate(labels["labels"]):
        for p in SECTORS:
            probes = [g for x in labels["designs"] if x["parity"]==p for g in x["gauges"]]
            check(len(probes)==18 and t[p]["yes"]==all(
                g["gain"][i]<1e4 and g["error"][i]<1e-6 for g in probes),"forecast")
            check(t[p]["single"]==all(g["column"][i]>1e-4 for g in probes),"column")
        check(t["yes"]==(t["odd"]["yes"] and t["even"]["yes"]),"pair")
        check(t["single"]==(t["odd"]["single"] and t["even"]["single"]),"both columns")
        check(t["radius"]==(math.sqrt(names[i])<=61.30*math.sqrt(2)/(2*math.pi)),"radius")
    check(wave["ok"],"masked wave invalid")
    for obj in (wave,answers):
        check([r["seed"] for r in obj["rows"]]==[s for s,v in obj["minima"] if v<1e-10],"census")
    check(len(wave["rows"])==len(values["rows"])==len(answers["rows"])>=6,"locations")
    for i,m in enumerate((27,29)):
        for p in SECTORS:
            d = int(p=="odd")
            free = [[a,b] for a in range(1+d,m+1) for b in range(d,a+1-d)
                    if a*a+b*b<=m*m and all((a*a+b*b)%q!=0 for q in names)]
            check(free==wave["addresses"][i][p],"support")
            check(all(len(r["fits"][i][p]["coef"])==len(free) for r in wave["rows"]),"dimension")
    ref,drift,coupling = [],[],[]
    for w,v,g in zip(wave["rows"],values["rows"],answers["rows"],strict=True):
        check(w["seed"]==v["seed"] and "failure" not in g and w["ok"],"row identity")
        check(len(w["fits"])==len(v["fits"])==len(g["fits"])==2,"resolutions")
        drift.append(max(abs(x["r"]-y["r"]) for x in w["fits"] for y in g["fits"]))
        for x in w["fits"]:
            coupling.extend([x["locator_leak"],x["odd"]["coupling"],x["even"]["coupling"]])
        a,b = g["fits"]
        ref.append(max(*a["errors"],*b["errors"],*(float(np.max(np.abs(
                    np.array(a[k])-b[k]))) for k in ("odd","even","full"))))
    for obj in (wave,answers):
        centers = [r["fits"][0]["r"] for r in obj["rows"]]
        check(centers==sorted(set(centers)) and 60.30<=min(centers)<=max(centers)<62.30,"order")
        check(min(np.diff(centers))>2e-7,"unique")
    check(max(ref)<1e-6 and max(drift)<1e-7 and max(coupling)<1e-8,"reference or fit")
    return dict(reference=max(ref),drift=max(drift),coupling=max(coupling))


def confusion(y,t):
    tp,fp,fn,tn = [sum(a==u and b==v for a,b in zip(y,t,strict=True))
                   for u,v in [(1,1),(1,0),(0,1),(0,0)]]
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,correct=tp+tn)


def run():
    pins = {p:pin(p) for p in FILES+["verify298.py"]}
    check(pins[FILES[0]]==LABELS,"forecast digest")
    check(pins[FILES[1]]=="fc87dff0ded167ab4dc16d28280320e7ecc23dbb7523e026c10bbd2bec9d41d9","waves")
    check(pins[FILES[2]]=="05ccf24b939e0f411e493b4a4aef90552c5d7c42463eade751a658f75caae198","values")
    labels,wave,values,answers = map(load,FILES)
    status = audit(labels,wave,values,answers)
    def table(obj,key,read=False):
        return np.array([[f[key]["full"] if read and key in SECTORS else f[key]
                          for f in row["fits"]] for row in obj["rows"]])
    def distances(x,y):
        return np.abs(x[:,:,None]-y[:,None,:]).max(axis=(1,2))
    q = table(values,"full")
    truth = table(answers,"full")
    sham = table(values,"sham")
    check(q.shape==truth.shape==sham.shape==(len(answers["rows"]),2,15,2),"sizes")
    metrics = {p:distances(table(values,p,True),table(answers,p)) for p in SECTORS}
    metrics["pair"] = distances(q,truth).max(axis=-1)
    metrics["sham"] = distances(sham,truth).max(axis=-1)
    metrics["shift"] = distances(np.roll(q,-1,axis=0),truth).max(axis=-1)
    metrics["zero"] = distances(np.zeros_like(q),truth).max(axis=-1)
    metrics["motion"] = np.max(abs(q-sham),axis=-1).min(axis=1)
    cases = []
    for i,row in enumerate(labels["labels"]):
        counts = {p:int((v[:,i]<TOL).sum()) for p,v in metrics.items() if p!="motion"}
        passed = {p:c==len(q) for p,c in counts.items()}
        worst = {p:float(v[:,i].max()) for p,v in metrics.items() if p!="motion"}
        moved = float(metrics["motion"][:,i].min())
        control = moved>1e-4 and not any(passed[p] for p in ("sham","shift","zero"))
        cases.append(dict(norm=row["norm"],predict=row["yes"],passed=passed,counts=counts,
                          worst=worst,motion=moved,control=control))
        print(row["norm"],row["yes"],counts,"max",worst["pair"],flush=True)
    target = [x["passed"]["pair"] for x in cases]
    pred = [x["predict"] for x in cases]
    comparisons = {p:confusion([r[p] for r in labels["labels"]],target)
                   for p in ("yes","radius","single")}
    comparisons.update(reverse=confusion(pred[::-1],target),all=confusion([True]*15,target),
                       none=confusion([False]*15,target))
    for p in SECTORS:
        comparisons[p] = confusion([r[p]["yes"] for r in labels["labels"]],
                                   [x["passed"][p] for x in cases])
    best = [confusion([j<i for j in range(15)],target)["correct"] for i in range(16)]
    controls = all(x["control"] for x in cases if x["predict"])
    c = comparisons["yes"]
    ok = controls and 3<=sum(pred)<=12 and c["fp"]==0 and c["correct"]>=12
    out = dict(inputs=pins,levels=[x["fits"][0]["r"] for x in answers["rows"]],
               cases=cases,comparison=comparisons,radius_prefix_correct=best,
               controls=controls,screen_pass=ok,exact=pred==target,status=status,
               errors={k:v.tolist() for k,v in metrics.items()})
    print(status,comparisons,"controls",controls,"useful",ok,"exact",out["exact"])
    json.dumps(out,allow_nan=False)
    check(all(pin(p)==v for p,v in pins.items()),"seal restoration")
    save("score298.json",out)


if __name__=="__main__":
    run()
