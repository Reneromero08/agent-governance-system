"""Score sealed predictions, random controls and the independent Mellin diagnostic.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh verify295.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict withheld prime powers from square-free odd modes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new numerical Picard candidates on 54.15 <= r < 56.15
OFF-FRAME: numerical parity transfer and a conditional Mellin continuation
"""
from itertools import product
from pathlib import Path
from math import sqrt,log
from cmath import exp
import json
import sys

from controls295 import controls
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"one_digit"))
from design282 import pin,save,check

ODD = "66a27fd8e5446fa0fca8a215487063bd9684d4a5eb8a3c47c662d1c43ca9a16a"


def local(x,n):
    z = exp(-(.55+1j)*log(n))
    radius = 1 if abs(x)<=2 else (abs(x)+sqrt(x*x-4))/2
    t = radius*abs(z)
    if t>=1:
        return dict(converges=False)
    a,b,y = 1.,x,0j
    for k in range(32):
        y += a*z**k
        a,b = b,x*b-a
    rem = abs(y-1/(1-x*z+z*z))
    bound = t**32*(33-32*t)/(1-t)**2
    return dict(converges=True,radius=radius,error=rem,bound=bound,ok=rem<=bound+2e-14)


def H(x,k):
    return {2:x*x-1,3:x**3-2*x,4:x**4-3*x*x+1,5:x**5-4*x**3+3*x}[k]


def run():
    pins = {p:pin(p) for p in ["verify295.py","controls295.py","odd295.json","even295.json"]}
    check(pins["odd295.json"]==ODD,"seal")
    odd,even = [json.loads(Path(p).read_bytes()) for p in ("odd295.json","even295.json")]
    for obj in (odd,even):
        check(all(pin(f)==v for f,v in obj["inputs"].items()),"input")
    center = json.loads(Path("centers295.json").read_bytes())
    targets = odd["targets"]
    stable = [r for r in odd["rows"] if "failure" not in r]
    cases,errors,pairs,local_checks = [],[],[],[]
    for r,o,e in zip(center,stable,even["rows"],strict=True):
        check(r==o["r"]==e["r"],"center")
        if not e["passed"]:
            continue
        delta = [[abs(a-b) for a,b in zip(x["values"],y["values"],strict=True)]
                 for x,y in product(o["fits"],e["fits"])]
        worst = list(map(max,zip(*delta)))
        errors.append(worst)
        u,v = o["fits"][0],e["fits"][0]
        pairs.append((u,v))
        for j,n in enumerate((5,13,17)):
            local_checks.extend(local(x,n) for x in u["branches"][j])
        baselines = {"zero":[],"plain_powers":[],"no_gap":[],"visible_mean":[],"formula":[]}
        for (j,k),observed in zip(targets,v["values"],strict=True):
            a,b = u["branches"][j]
            m = u["mu"][j]
            vals = (0,(a**k+b**k)/2,H(m,k),H(v["primes"][j],k),(H(a,k)+H(b,k))/2)
            for col,value in zip(baselines.values(),vals):
                col.append(abs(value-observed))
        axis = []
        for i in range(2):
            first,second = [f["axis"][i] for f in e["fits"]]
            L = complex(*first["L"])
            axis.append(dict(value=first["L"],difference=abs(L-complex(*second["L"])),
                             partial_difference=abs(L-complex(*first["partial16"]))))
        cases.append(dict(r=r,errors=worst,comparators=baselines,axis=axis))
    counts = dict(located=len(odd["rows"]),stable=len(stable),even=len(cases))
    if len(cases)>=6:
        tests = controls(pairs)
        check(tests["gram_drift"]<1e-10,"rotation control")
        counts.update(errors=list(map(max,zip(*errors))),
                      successes=[sum(x<1e-5 for x in col) for col in zip(*errors)],
                      complete=sum(max(row)<1e-5 for row in errors),
                      baselines={k:sum(z<1e-5 for c in cases for z in c["comparators"][k])
                                 for k in cases[0]["comparators"]},
                      random=tests,local_pass=sum(x.get("ok",False) for x in local_checks),
                      axis_drift=[max(c["axis"][i]["difference"] for c in cases) for i in range(2)],
                      direct_gap=max(c["axis"][0]["partial_difference"] for c in cases))
    check(pin("odd295.json")==ODD,"restoration")
    save("score295.json",dict(inputs=pins,cases=cases,local=local_checks,summary=counts))
    print(counts)


if __name__=="__main__":
    run()
