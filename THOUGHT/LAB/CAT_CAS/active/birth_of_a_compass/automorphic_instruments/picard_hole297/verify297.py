"""Score sealed predictions against a separate no-seed full spectrum search.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify297.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict both weights of an interior omitted prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 58.25 <= r < 60.25
OFF-FRAME: numerical transfer under supplied global and paired symmetries
"""

from pathlib import Path
import json
import sys
import math
import cmath

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check,pin,save

WAVE = "23f8e9d0bf0b57a01103ae47c65d257d095efd954b15bfc4acaad3909efbedf5"
FORECAST = "982d1387dbc40a024aa08c77ea0747c906a8fcf5391c89897dba029816a82f70"
TOL = 1e-5


def load(name,root):
    v = json.loads(Path(name).read_bytes())
    json.dumps(v,allow_nan=False)
    check(all(pin(Path(root)/p)==digest for p,digest in v["inputs"].items()),"pin "+name)
    return v


def delta(x,y):
    return max(abs(a-b) for a,b in zip(x,y,strict=True))


def local(values):
    z = cmath.exp(-(.5+1j)*math.log(29))
    return 1/((1-values[0]*z+z*z)*(1-values[1]*z+z*z))


def compare(w,f,g,other):
    check(w["seed"]==f["seed"] and w["ok"] and f["ok"],"record")
    check(len(w["fits"])==len(f["fits"])==len(g["fits"])==2,"resolutions")
    truth = [t["values"] for t in g["fits"]]
    ref = max(*g["errors"],delta(*truth),*[max(t["residual"],t["mixed"]) for t in g["fits"]])
    drift = max(abs(x["r"]-g["r"]) for x in w["fits"])
    moved = min(x["moved"] for x in f["fits"])
    fit = max(max(t["residual"],t["kernel"]) for t in w["fits"])
    naive = min(t["zero_fill"] for t in w["fits"])
    predictions = [x["full"]["values"] for x in f["fits"]]
    faults = [x["sham"]["values"] for x in f["fits"]]
    shifted = [x["full"]["values"] for x in other["fits"]]
    err = [max(abs(x[i]-y[i]) for x in predictions for y in truth) for i in range(5)]
    odd = max(delta(x["full"]["odd"],g["odd"]) for x in f["fits"])
    mixed = max(x["full"]["mixed"] for x in f["fits"])
    # Require controls to miss the branch pair even on the easiest pairing.
    def best(xs):
        return min(delta(x[:2],y[:2]) for x in xs for y in truth)
    rev,shift,zero = best(faults),best(shifted),best([[0,0]])
    for values in predictions+truth:
        check(len(values)==5 and abs((values[0]+values[1])/2-values[2])<1e-10,"mean")
    passed = (ref<1e-6 and max(drift,fit,w["drift"])<1e-7 and moved>1e-4 and
              naive>TOL and max(*err,odd,mixed)<TOL and min(rev,shift,zero)>=TOL)
    return dict(r=g["r"],ref=ref,drift=drift,fit=fit,naive=naive,moved=moved,
                values=predictions[-1],truth=truth[-1],errors=err,branch=max(err[:2]),
                products=max(err[2:]),odd=odd,mixed=mixed,reverse=rev,shift=shift,zero=zero,
                factor=max(abs(local(x)-local(y)) for x in predictions for y in truth),passed=passed)


def run():
    paths = ["wave297.json","forecast297.json","answers297.json","geometry297.json",
             "checks297.json","verify297.py"]
    pins = {p:pin(p) for p in paths}
    check(pins[paths[0]]==WAVE and pins[paths[1]]==FORECAST,"seals")
    wave,forecast,answers = [load(p,"..") for p in paths[:3]]
    design,extra = [load(p,".") for p in paths[3:5]]
    for v,expected in zip([wave,forecast,answers],
            [{"geometry297.json"},{"wave297.json"},set()],strict=True):
        check({Path(x).name for x in v["inputs"] if x.endswith(".json")}==expected,"data boundary")
    for v in [wave,answers]:
        check([s for s,e in v["minima"] if e<1e-10]==[r["seed"] for r in v["rows"]],"selection")
    for i,m in enumerate((27,29)):
        free = [[a,b] for a in range(2,m+1) for b in range(1,a)
                if a*a+b*b<=m*m and (a*a+b*b)%29]
        check(wave["addresses"][i]==free,"prime or multiple")
        check(all(len(r["fits"][i]["coef"])==len(free) for r in wave["rows"]),"width")
    for p,t in zip(design["designs"],extra["designs"],strict=True):
        check(p["radius"]==t["radius"] and p["leak"]<1e-8 and sum(p["rows"])>p["width"],"design")
        check([r["r"] for r in t["records"]]==[x["r"] for r in wave["rows"] for x in r["fits"]],"points")
        check(all(z["live"]>.1 and z["gain"]<1e4 and z["error"]<1e-6 and z.get("coupling",0)<1e-8
                  for z in p["gauges"]+t["records"]),"intervention")
    w,f,g = [v["rows"] for v in (wave,forecast,answers)]
    check(wave["ok"] and forecast["ok"] and len(w)==len(f)>=6,"panel")
    mismatch = (len(g)!=len(w) or any("failure" in t for t in g) or
                any(abs(a["fits"][0]["r"]-b["r"])>=1e-7 for a,b in zip(w,g)))
    scores = [] if mismatch else [compare(*v) for v in zip(w,f,g,f[1:]+f[:1],strict=True)]
    result = dict(inputs=pins,masked=len(w),ordinary=len(g),mismatch=mismatch,scores=scores,
                  passed=not mismatch and all(x["passed"] for x in scores))
    if scores:
        check([s["r"] for s in scores]==sorted(set(s["r"] for s in scores)),"order")
        for k in ("drift","fit","naive","ref","branch","products","odd","mixed","moved",
                  "reverse","shift","zero","factor"):
            values = [s[k] for s in scores]
            print(k,min(values),max(values))
    print("pass",result["passed"],len(w),len(g))
    json.dumps(result,allow_nan=False)
    check(all(pin(p)==v for p,v in pins.items()),"seal restoration")
    save("score297.json",result)


if __name__=="__main__":
    run()
