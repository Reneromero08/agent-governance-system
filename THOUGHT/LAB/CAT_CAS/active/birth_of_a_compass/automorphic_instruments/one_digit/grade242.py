"""Compare all frozen spatial alarm lists against exhausted purchase decisions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""

import numpy as np
from bound235 import load,pins
from forecast242 import SIZES,panel,issue,SOURCE
from peel227 import need,mode,encoded,save

SRC = (*SOURCE,"grade242.py","forecast242.json","screen242.json","screen242.py")


def ranks(x,record):
    positives = record["buys"]
    m = len(positives)
    a = np.array(positives,dtype=np.int64)
    # Keep ties and report the complete interval of occupied ranks.
    counts = {str(i):[int(x[i]),int((x<x[i]).sum())+1,int((x<=x[i]).sum())] for i in positives}
    prices = {}
    for b,cut in issue(x)["budget"].items():
        warnings = cut["warn"]
        hits = int((x[a]<=cut["cut"]).sum())
        prices[b] = [warnings,hits,warnings-hits,m-hits]
    return dict(positive=counts,prices=prices,
                all_cost=max((v[-1] for v in counts.values()),default=None))


def verdict(group,positive):
    def get(k,b):
        return group[k]["prices"][str(b)][:2]
    _,a = get("unit1+",100)
    _,b = get("unit1|",100)
    w,p = get("amp14+",1000)
    v,q = get("amp14|",1000)
    _,t = get("unit14+",1000)
    if not positive:
        return None
    return dict(shape=2*a>=positive and a>b,amplitude=10*p>=9*positive and w*q<v*p,
                gain_loss=t<p)


def run(write):
    frozen = load("forecast242.json")["panels"]
    screen = load("screen242.json")["results"]
    out = {}
    for g,n in SIZES.items():
        sets = (g,g+"_stress")
        tables = {s:{} for s in sets}
        for k,x in panel(g):
            need(issue(x)==frozen[g][k],"Changed prediction")
            for s in sets:
                tables[s][k] = ranks(x,screen[s])
        for s in sets:
            table = tables[s]
            m = len(screen[s]["buys"])
            need(len(table)==len(frozen[g])==31 and screen[s]["n"]==n,"Panel size")
            v = verdict(table,m)
            out[s] = dict(n=n,positives=m,verdict=v,arms=table)
            print(s,m,v)
            if s==g:
                for k,r in table.items():
                    print(k,*[p[:2] for p in r["prices"].values()],r["all_cost"])
    save("grade242.json",encoded(dict(inputs=pins(*SRC),results=out)),write)


if __name__=="__main__":
    run(mode())
