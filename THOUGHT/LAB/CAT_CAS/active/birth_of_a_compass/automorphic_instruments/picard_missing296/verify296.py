"""Replay the sealed slopes and compare against the independent even grade.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify296.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover an omitted Gaussian prime from global automorphy
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new Picard candidates on 56.20 <= r < 58.20
OFF-FRAME: cross-parity numerical diagnostic under supplied Hecke symmetry
"""

from pathlib import Path
import json
import sys
import math
import cmath

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import check, pin, save

SEAL = "b34129824a03d427a2218397f938f18903f5aa0d06034d7628cba4082c27f265"
CENTERS = "bb1943227b2ab17813602150a17e7b15251bed2860c2e88e845ed20e2f59b17f"
TOL = 1e-5


def read(path):
    data = json.loads(Path(path).read_bytes())
    check(all(pin(k)==v for k,v in data.get("inputs",{}).items()),"input hash")
    json.dumps(data,allow_nan=False)
    return data


def distance(x,y):
    check(len(x)==len(y)==5,"five values")
    return max(abs(a-b) for a,b in zip(x,y,strict=True))


def slopes(f):
    ma,da = f["anchor"]
    def dot(x,y):
        return math.fsum(a*b for a,b in zip(x,y,strict=True))
    for name,k in [("action","full"),("broken","omit")]:
        t = f[name]
        w,e = f["W"],f["even_anchor"]
        check(len(t)==12 and len(w)==len(e)==6 and da>0,"sites")
        m = dot(w,[t[i]-t[i+6] for i in range(6)])/(2*dot(w,w))
        d = da*dot(e,[t[i]+t[i+6] for i in range(6)])/(2*dot(e,e))
        check(distance(f[k]["values"],[m+d,m-d,m,ma*m+da*d,ma*m-da*d])<1e-12,"slopes")


def factor(x):
    z = cmath.exp(-(.5+1j)*math.log(1021))
    return 1/((1-x[0]*z+z*z)*(1-x[1]*z+z*z))


def grade(o,e,b,shift):
    check(o["r"]==e["r"] and b["seed"]==o["seed"],"binding")
    f,g = o["fits"],e["fits"]
    check(len(f)==len(g)==2,"two resolutions")
    for x in f:
        slopes(x)
    for y in g:
        ma,da = y["anchor"]
        u,v,m,c,h = y["values"]
        check(da>0 and abs(m-(u+v)/2)<1e-12 and abs((c-h)-da*(u-v))<1e-12,"even")
    spread = distance(g[0]["values"],g[1]["values"])
    even = max(spread,e["kernel"],*[max(y["mixed"],y["residual"]) for y in g])
    resid = max(max(x["full"]["residuals"]) for x in f)
    null = max(x["null"] for x in f)
    truth = [y["values"] for y in g]
    def worst(xs):
        return max(distance(x,y) for x in xs for y in truth)
    pred = [x["full"]["values"] for x in f]
    err = [max(abs(x[i]-y[i]) for x in pred for y in truth) for i in range(5)]
    delta = max(abs(factor(x)-factor(y)) for x in pred for y in truth)
    val = factor(pred[1])
    return dict(r=o["r"],values=pred[1],reference=truth[1],errors=err,odd=max(o["errors"]),
                site=resid,even=even,null=null,full=max(err),branch=max(err[:2]),
                omit=worst([x["omit"]["values"] for x in f]),zero=worst([[0.]*5]),
                shift=worst([x["full"]["values"] for x in shift["fits"]]),
                direct=worst([b["values"]]),local=[val.real,val.imag],factor_error=delta)


def run():
    paths = ["forecast296.json","centers296.json","even296.json","direct296.json","verify296.py"]
    pins = {p:pin(p) for p in paths}
    check(pins[paths[0]]==SEAL and pins[paths[1]]==CENTERS,"seal")
    o,e,b = [read(p) for p in (paths[0],paths[2],paths[3])]
    c = json.loads(Path(paths[1]).read_bytes())
    rows = o["rows"]
    check([s for s,v in o["minima"] if v<1e-10]==[x["seed"] for x in rows],"selection")
    check(len(c)>=6 and c==sorted(set(c))==[x["r"] for x in rows],"census")
    check(all(56.2<=t<58.2 for t in c),"band")
    scores = [grade(*v) for v in zip(rows,e["rows"],b["rows"],rows[1:]+rows[:1],strict=True)]
    methods = ["full","branch","omit","zero","shift","direct"]
    counts = {k:sum(s[k]<TOL for s in scores) for k in methods}
    limits = dict(odd=1e-8,even=1e-6,site=TOL,null=1e-8,full=TOL)
    peaks = {k:max(s[k] for s in scores) for k in set(methods+list(limits)+["factor_error"])}
    passed = all(peaks[k]<limit for k,limit in limits.items()) and all(
        counts[k]<len(c) for k in ["omit","zero","shift"])
    check(all(pin(p)==v for p,v in pins.items()),"seal restoration")
    result = dict(inputs=pins,counts=counts,maxima=peaks,passed=passed,scores=scores)
    print(json.dumps([counts,peaks,passed],sort_keys=True))
    json.dumps(result,allow_nan=False)
    save("score296.json",result)


if __name__=="__main__":
    run()
