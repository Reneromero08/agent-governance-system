"""Check source pins, normalized functional readings and the common label exchange.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from itertools import combinations
from math import isqrt

from design282 import check,save,pin
from predict286 import load,ANG,PAIRS,predictions
from reverse286 import TIMES,product_value
from sample242 import seeds


def run():
    files = ["sealed286","score286","reverse286","balls286","relay286"]
    for f in files:
        check(all(pin(k)==v for k,v in load(f+".json")["inputs"].items()),"changed input "+f)
    check(pin("relay286.holo")==load("relay286.json")["hash"],"checkpoint")
    forecasts = load("sealed286.json")["rows"]
    check([r["seed"] for r in forecasts]==list(seeds()),"ID order")
    q = load("score286.json")
    signs = {"gas":0,"angular":0}
    ambiguity = 0
    for r,obs in zip(forecasts,q["rows"],strict=True):
        for lane in signs:
            view = r[lane]
            d = view["d"]
            alt = dict(mu=view["mu"],d=[-v for v in d])
            signs[lane] += sum((d[i]*d[j]>0)==(y==1) for (i,j),y in zip(PAIRS,obs["signs"],strict=True))
            check(predictions(alt)["even"]==view["even"],"exchange")
            for k in ANG:
                for t in TIMES:
                    check(abs(product_value(view,k,3+1j*t)-product_value(alt,k,3+1j*t))<1e-12,"swap")
                    ambiguity += 1
    balls = load("balls286.json")
    results = []
    for idx,col in enumerate(zip(*balls["rows"],strict=True)):
        clearance,i,j = min((isqrt((x-u)**2+(y-v)**2)-r-s,i,j)
                            for (i,(x,y,r)),(j,(u,v,s)) in combinations(enumerate(col),2))
        # Check all pairs directly on the integer display grid.
        check(clearance>0 and balls["counts"][idx]==66,"site overlap")
        results.append(dict(clearance=clearance,pair=[i,j]))
    check(results[0]["clearance"]>2*630000000000,"order 4 noise budget")
    return dict(inputs={f+".json":pin(f+".json") for f in files}|{"audit286.py":pin("audit286.py")},
                signs=signs,global_exchanges=ambiguity,sites=results,scale=balls["scale"])


if __name__=="__main__":
    out = run()
    print(out["signs"],out["global_exchanges"],out["sites"][0])
    save("audit286.json",out)
